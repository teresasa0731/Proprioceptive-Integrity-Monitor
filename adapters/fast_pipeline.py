"""Fast P1--P6 path for the Pi4: same values, no collision/constraint solver.

Why this exists
---------------
The reference online path calls ``mujoco.mj_forward`` six times per monitor
tick (GRF/tau estimator, P3/P4 kinematics, 2x2 for the two P5 momentum
hypotheses, and once more for P6).  The monitor model is posed with the
pelvis at the origin, so the feet penetrate the floor: ``mj_forward`` then
runs collision detection and the constraint solver (~45 contacts, ~200 efc
rows) although no monitor relation reads contacts, ``qacc`` or ``efc_*``.

Every quantity the relations read comes from the position/velocity stages:

* ``xmat``, ``geom_xpos``           -> mj_kinematics
* ``mj_jacBody`` (subtree_com, cdof) -> mj_comPos
* ``qM`` / ``mj_fullM``             -> mj_makeM (mj_crb on older MuJoCo)
* ``qfrc_bias``                     -> mj_comVel + mj_rne(flg_acc=0)

This module calls only those stages.  It also

* evaluates the two P5 hypotheses from one shared mass matrix; since ver3.2
  each hypothesis keeps its own P5 window (base velocity, qfrc_bias), because
  the reference resets the two hypothesis windows independently;
* lets P6 reuse the P3/P4 foot Jacobians (a Jacobian does not depend on
  qvel, so zeroing the base gyro needs no new forward pass).

Relation equations, HSMM, thresholds and windows are unchanged.  Use
``verify_fast_pipeline.py`` to check equality against the reference path.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from ours.ours_ver3_2.contact.hsmm import CoupledContactHSMM
from ours.ours_ver3_2.model.math3d import quat_to_matrix
from ours.ours_ver3_2.model.robot import RobotModel
from ours.ours_ver3_2.pipeline.build_residuals import (
    MODE_LOADED,
    UNIQUE_LOADED,
    load_contact_model,
)

try:
    from optimized_contact import OptimizedContactFeatureExtractor, OptimizedGrfTauEstimator
    from online_p1 import OnlineP1
    from online_p2 import OnlineP2
    from online_p6 import OnlineP6
except ModuleNotFoundError:
    try:
        from adapters.optimized_contact import OptimizedContactFeatureExtractor, OptimizedGrfTauEstimator
        from adapters.online_p1 import OnlineP1
        from adapters.online_p2 import OnlineP2
        from adapters.online_p6 import OnlineP6
    except ModuleNotFoundError:
        from replay.optimized_contact import OptimizedContactFeatureExtractor, OptimizedGrfTauEstimator
        from replay.online_p1 import OnlineP1
        from replay.online_p2 import OnlineP2
        from replay.online_p6 import OnlineP6

import time

_MAKE_M = getattr(mujoco, "mj_makeM", None) or mujoco.mj_crb


def forward_positions(model, data) -> None:
    """Stages needed for xmat/geom_xpos/Jacobians (no collision)."""
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)


def forward_bias(model, data) -> None:
    """qfrc_bias exactly as mj_fwdVelocity computes it (after positions)."""
    mujoco.mj_comVel(model, data)
    mujoco.mj_rne(model, data, 0, data.qfrc_bias)


def full_mass(model, data, out: np.ndarray) -> np.ndarray:
    try:
        mujoco.mj_fullM(model, data, out)
    except TypeError:  # MuJoCo <= 3.2 binding
        mujoco.mj_fullM(model, out, data.qM)
    return out


# --------------------------------------------------------------------------
# Contact features (GRF/tau estimator)
# --------------------------------------------------------------------------
class FastGrfTauEstimator(OptimizedGrfTauEstimator):
    def _set_state(self, observed, with_joint_velocity=False, with_base_gyro=False):
        invalid = [name for name in observed
                   if name.startswith("gt_") or name.startswith("true_")]
        if invalid:
            raise ValueError(f"support estimator received GT fields: {sorted(invalid)}")
        required = {"observed_q", "observed_dq", "observed_gyro",
                    "observed_quaternion", "observed_tau"}
        missing = required - set(observed)
        if missing:
            raise KeyError(f"missing observed fields: {sorted(missing)}")
        self.data.qpos.fill(0.0)
        mujoco.mju_quat2Mat(self.rot_ws, np.asarray(observed["observed_quaternion"], dtype=np.float64))
        rot_wp = self.rot_ws.reshape(3, 3) @ self.site_to_pelvis.T
        mujoco.mju_mat2Quat(self.quat_pelvis, rot_wp.reshape(-1))
        self.data.qpos[3:7] = self.quat_pelvis
        self.data.qpos[self.log_to_qpos] = observed["observed_q"]
        self.data.qvel.fill(0.0)
        if with_base_gyro:
            self.data.qvel[3:6] = self.site_to_pelvis @ observed["observed_gyro"]
        if with_joint_velocity:
            self.data.qvel[self.log_to_dof] = observed["observed_dq"]
        self.data.qacc.fill(0.0)
        forward_positions(self.model, self.data)
        forward_bias(self.model, self.data)


class FastContactFeatureExtractor(OptimizedContactFeatureExtractor):
    def reset(self, metadata):
        self.dt = float(metadata["simulation_dt"])
        self.estimator = FastGrfTauEstimator(
            self.xml, self.spec, self.support["grf_tau"], metadata,
        )
        self.body_weight = float(
            np.sum(self.estimator.model.body_mass)
            * np.linalg.norm(self.estimator.model.opt.gravity)
        )
        self.previous_fz = np.zeros(2)
        self.short_energy = 0.0
        self.long_energy = 0.0


# --------------------------------------------------------------------------
# P3/P4 kinematics shared with P6
# --------------------------------------------------------------------------
class FastSharedKinematics:
    """P3/P4 from one Jacobian pass; P6 reuses the cached Jacobians."""

    def __init__(self, robot: RobotModel):
        self.robot = robot
        nv = robot.model.nv
        self.jacp = np.empty((2, 3, nv), dtype=float)
        self.jacr = np.empty((2, 3, nv), dtype=float)
        self.foot_velocity = np.empty((2, 3), dtype=float)
        self.p6_velocity = np.empty((2, 3), dtype=float)
        self.p3 = np.empty(2, dtype=float)
        self.p4 = np.empty(3, dtype=float)

    def reset(self) -> None:
        self.foot_velocity.fill(0.0)
        self.p6_velocity.fill(0.0)

    def set_state(self, obs: dict[str, Any]) -> None:
        r = self.robot
        d = r.data
        d.qpos[:] = 0.0
        d.qpos[3:7] = np.asarray(obs["can.quaternion"], float)
        d.qpos[r.log_to_qpos] = np.asarray(obs["txpdo.q"], float)
        d.qvel[:] = 0.0
        d.qvel[:3] = r.base_velocity
        d.qvel[3:6] = np.asarray(obs["can.gyro"], float)
        d.qvel[r.log_to_dof] = np.asarray(obs["txpdo.dq"], float)
        forward_positions(r.model, d)

    def evaluate_p3_p4(self) -> tuple[np.ndarray, np.ndarray]:
        r = self.robot
        for foot, body in enumerate(r.foot_ids):
            jacp = self.jacp[foot]
            jacr = self.jacr[foot]
            jacp.fill(0.0)
            jacr.fill(0.0)
            mujoco.mj_jacBody(r.model, r.data, jacp, jacr, int(body))
            rotation = r.data.xmat[int(body)].reshape(3, 3)
            self.p3[foot] = abs((rotation.T @ (jacr @ r.data.qvel))[1])
            self.foot_velocity[foot] = jacp @ r.data.qvel
        self.p4[:] = np.abs(self.foot_velocity[0] - self.foot_velocity[1])
        return self.p3, self.p4

    def update_foot_velocity(self) -> np.ndarray:
        """P6 foot velocity with the legacy zero base gyro (same Jacobians)."""
        self.robot.data.qvel[3:6] = 0.0
        qvel = self.robot.data.qvel
        for foot in range(2):
            self.p6_velocity[foot] = self.jacp[foot] @ qvel
        return self.p6_velocity


# --------------------------------------------------------------------------
# P5: two hypotheses, one dynamics pass
# --------------------------------------------------------------------------
class _HypothesisWindow:
    """Per-hypothesis P5 window state (mirrors one ver3.2 RobotModel)."""

    def __init__(self):
        self.base_velocity = np.zeros(3)
        self.last_mass = None
        self.last_imu = None
        self.last_momentum = [None, None]
        self.momentum_integral = [np.zeros(6), np.zeros(6)]
        self.qvel = None
        self.bias = None

    def reset_window(self) -> None:
        # Same as ours_ver3_2.model.robot.RobotModel._reset_window.
        self.base_velocity[:] = 0.0
        self.last_mass = None
        self.last_imu = None
        self.last_momentum = [None, None]
        self.momentum_integral = [np.zeros(6), np.zeros(6)]


class SharedMomentum:
    """Equivalent to the two ver3.2 RobotModel.momentum() calls (window semantics).

    ver3.2 resets each hypothesis window independently, so the two hypotheses
    no longer share a base velocity.  The mass matrix depends only on q and
    the quaternion and is still computed once per tick; qvel, qfrc_bias and
    the window state are kept per hypothesis.
    """

    def __init__(self):
        self.robot = RobotModel()

    def reset(self, metadata: dict[str, Any]) -> None:
        r = self.robot
        r.reset(metadata)
        nv = r.model.nv
        self.mass = np.empty((nv, nv), dtype=np.float64, order="C")
        self.windows = [_HypothesisWindow(), _HypothesisWindow()]
        self.previous_hold = None
        self.swing_start = np.full(2, np.nan)

    def update(self, obs: dict[str, Any], hold, hypotheses) -> None:
        """Advance both hypothesis windows by one tick.

        ``hold`` is the MAP-loaded vector; ``hypotheses`` lists the
        hypothesis-loaded vectors in slot order (UNIQUE_LOADED[0], [2]).
        """
        r = self.robot
        d = r.data
        hold = np.asarray(hold, bool)
        now = float(obs["time"])
        # Transition handling is identical for both hypothesis robots in the
        # reference (same hold sequence), and resets both windows.
        if self.previous_hold is None:
            self.previous_hold = hold.copy()
        for leg in range(2):
            if self.previous_hold[leg] and not hold[leg]:
                self.swing_start[leg] = now
                for w in self.windows:
                    w.reset_window()
            elif (not self.previous_hold[leg]) and hold[leg]:
                self.swing_start[leg] = np.nan
                for w in self.windows:
                    w.reset_window()
        self.previous_hold = hold.copy()
        for w, hyp in zip(self.windows, hypotheses):
            active = np.flatnonzero(~np.asarray(hyp, bool))
            if len(active) and hold[active[0]]:
                w.reset_window()

        # Positions and mass: shared (independent of qvel).
        d.qpos[:] = 0.0
        d.qpos[3:7] = np.asarray(obs["can.quaternion"], float)
        d.qpos[r.log_to_qpos] = np.asarray(obs["txpdo.q"], float)
        forward_positions(r.model, d)
        _MAKE_M(r.model, d)
        full_mass(r.model, d, self.mass)

        stamp = float(obs["can.timestamp"])
        dt_imu = float(obs.get("dt_imu", 0.0))
        updated = bool(obs["can.updated"])
        if updated:
            acceleration = quat_to_matrix(obs["can.quaternion"]) @ np.asarray(obs["can.specific_force"], float)
            acceleration = acceleration + np.asarray((0.0, 0.0, -9.81))
        gyro = np.asarray(obs["can.gyro"], float)
        dq = np.asarray(obs["txpdo.dq"], float)
        for w in self.windows:
            dt = dt_imu if w.last_imu is not None else 0.0
            w.last_imu = stamp
            if updated:
                w.base_velocity += acceleration * max(dt, 0.0)
            d.qvel[:] = 0.0
            d.qvel[:3] = w.base_velocity
            d.qvel[3:6] = gyro
            d.qvel[r.log_to_dof] = dq
            forward_bias(r.model, d)
            w.qvel = d.qvel.copy()
            w.bias = d.qfrc_bias.copy()
        self.tau = np.asarray(obs["txpdo.tau"], float)
        self.now = now
        self.dt_imu = dt_imu

    def residual(self, slot: int, hold, hypothesis_loaded) -> np.ndarray:
        r = self.robot
        w = self.windows[slot]
        hold = np.asarray(hold, bool)
        hypothesis_loaded = np.asarray(hypothesis_loaded, bool)
        mass = self.mass
        dt = max(self.dt_imu, np.finfo(float).eps)
        mdot = np.zeros_like(mass) if w.last_mass is None else (mass - w.last_mass) / dt
        w.last_mass = mass.copy()
        out = np.full(2, np.nan)
        for leg in range(2):
            dof = r.leg_dof[leg]
            log = r.leg_log[leg]
            p = mass[dof] @ w.qvel
            if hypothesis_loaded[leg] or hold[leg] or not np.isfinite(self.swing_start[leg]):
                w.last_momentum[leg] = p.copy(); w.momentum_integral[leg] = np.zeros(6); continue
            if self.now - float(self.swing_start[leg]) <= 0.1 + 1e-12:
                w.last_momentum[leg] = p.copy(); w.momentum_integral[leg] = np.zeros(6); continue
            if w.last_momentum[leg] is None:
                w.last_momentum[leg] = p.copy(); w.momentum_integral[leg] = np.zeros(6); continue
            integrand = self.tau[log] + mdot[dof] @ w.qvel - w.bias[dof]
            w.momentum_integral[leg] += self.dt_imu * integrand
            out[leg] = np.linalg.norm(p - w.last_momentum[leg] - w.momentum_integral[leg])
        return out


# --------------------------------------------------------------------------
# Base evaluator and full adapter
# --------------------------------------------------------------------------
class FastOnlineBaseEvaluator:
    def __init__(self, root: Path):
        self.root = Path(root)
        emission, exits = load_contact_model()
        self.features = FastContactFeatureExtractor(self.root)
        self.filter = CoupledContactHSMM(emission, exit_probability=exits)
        self.kinematics = RobotModel()
        self.shared = FastSharedKinematics(self.kinematics)
        self.momentum = SharedMomentum()
        self.transition_exclusion_s = 0.1

    def reset(self, metadata: dict[str, Any]) -> None:
        self.features.reset(metadata)
        self.filter.reset()
        self.kinematics.reset(metadata)
        self.shared.reset()
        self.momentum.reset(metadata)
        self.previous_loaded = None
        self.exclude_until = np.full(2, -np.inf)
        self.previous_imu = None

    def step(self, obs: dict[str, Any]) -> dict[str, Any]:
        # ver3.2: IMU timestamp delta between monitor ticks (as in
        # ours_ver3_2.pipeline.build_residuals.ResidualGenerator.step).
        obs = dict(obs)
        stamp = float(obs["can.timestamp"])
        obs["dt_imu"] = 0.0 if self.previous_imu is None else max(stamp - self.previous_imu, 0.0)
        self.previous_imu = stamp
        observed = {
            "observed_q": np.asarray(obs["txpdo.q"], float),
            "observed_dq": np.asarray(obs["txpdo.dq"], float),
            "observed_tau": np.asarray(obs["txpdo.tau"], float),
            "observed_gyro": np.asarray(obs["can.gyro"], float),
            "observed_specific_force": np.asarray(obs["can.specific_force"], float),
            "observed_quaternion": np.asarray(obs["can.quaternion"], float),
        }
        feature, _ = self.features.step(
            observed,
            {"time": float(obs["time"]), "imu_timestamp": float(obs["can.timestamp"])},
        )
        mode, _, surprise = self.filter.step(feature)
        loaded = MODE_LOADED[int(np.argmax(mode))]
        touchdown = np.zeros(2, bool) if self.previous_loaded is None else loaded & ~self.previous_loaded
        transition = np.zeros(2, bool) if self.previous_loaded is None else loaded != self.previous_loaded
        now = float(obs["time"])
        self.exclude_until[transition] = now + self.transition_exclusion_s
        self.previous_loaded = loaded.copy()

        self.shared.set_state(obs)
        p3, p4 = self.shared.evaluate_p3_p4()

        collapsed = np.asarray((mode[0], mode[1] + mode[3], mode[2]))
        candidate = np.full((3, 2), np.nan)
        self.momentum.update(obs, loaded, (UNIQUE_LOADED[0], UNIQUE_LOADED[2]))
        for slot, hypothesis in enumerate((0, 2)):
            candidate[hypothesis] = self.momentum.residual(
                slot, loaded, UNIQUE_LOADED[hypothesis]
            )
        eligibility = (~UNIQUE_LOADED).astype(float)
        weights = collapsed[:, None] * eligibility
        finite = np.isfinite(candidate)
        denominator = np.where(finite, weights, 0).sum(axis=0)
        numerator = np.sum(np.where(finite, candidate, 0) * weights, axis=0)
        p5 = np.divide(numerator, denominator, out=np.full(2, np.nan),
                       where=denominator > 1e-8)
        p5[loaded | (now <= self.exclude_until + 1e-12)] = np.nan
        return {
            "mode_probability": mode,
            "mode_surprise": surprise,
            "p3": p3.copy(),
            "p4": p4.copy(),
            "p5": p5,
        }


class FastOnlineInvariantAdapter:
    """Drop-in replacement for OnlineInvariantAdapter (same outputs/timing keys)."""

    def __init__(self, root: Path, p1_window_s: float = 0.1,
                 p2_window_s: float = 0.5, p6_window_s: float = 0.1):
        self.root = Path(root)
        self.generator = FastOnlineBaseEvaluator(root=self.root)
        self.online_p6 = OnlineP6(self.generator.kinematics, window_s=p6_window_s)
        # P6 reads the Jacobians cached by the P3/P4 pass.
        self.online_p6.shared = self.generator.shared
        self.online_p1 = OnlineP1(window_s=p1_window_s)
        self.online_p2 = OnlineP2(window_s=p2_window_s)

    def reset(self, metadata: dict[str, Any]) -> None:
        self.dt = float(metadata["simulation_dt"])
        self.generator.reset(metadata)
        self.online_p6.reset(metadata)
        self.online_p6.shared = self.generator.shared
        self.online_p1.reset(metadata)
        self.online_p2.reset(metadata)

    def step(self, obs: dict[str, Any]) -> dict[str, Any]:
        total_start = time.perf_counter_ns()
        base = self.generator.step(obs)
        base_ns = time.perf_counter_ns() - total_start

        t = time.perf_counter_ns()
        p1, p1_valid = self.online_p1.step(obs)
        p1_ns = time.perf_counter_ns() - t

        t = time.perf_counter_ns()
        p2 = self.online_p2.step(obs)
        p2_ns = time.perf_counter_ns() - t

        t = time.perf_counter_ns()
        p6, p6_valid = self.online_p6.step_shared(obs, base["mode_probability"])
        p6_ns = time.perf_counter_ns() - t

        residual = np.concatenate((p1, p2, base["p3"], base["p4"], base["p5"], p6))
        valid = np.concatenate((p1_valid, np.isfinite(p2), np.isfinite(base["p3"]),
                                np.isfinite(base["p4"]), np.isfinite(base["p5"]), p6_valid))
        return {
            **base,
            "p1": p1, "p1_valid": p1_valid, "p2": p2, "p6": p6, "p6_valid": p6_valid,
            "residual": residual, "valid": valid,
            "timing_ns": {
                "base": int(base_ns), "p1": int(p1_ns), "p2": int(p2_ns),
                "p6": int(p6_ns), "total": int(time.perf_counter_ns() - total_start),
            },
        }
