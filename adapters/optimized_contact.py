"""Allocation-reduced GRF/tau contact feature extractor for Pi4.

The numerical equations are the frozen ``GrfTauEstimator`` equations.  This
adapter only reuses MuJoCo/NumPy workspaces between ticks; it does not change
the contact model, thresholds, filter, or feature definitions.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from deploy.deploy_mujoco.detectors.support_estimators import GrfTauEstimator
from ours.ours_ver3.contact.features import ContactFeatureExtractor

try:
    from native_grf_tau import pack_wrench_system as _native_pack_wrench_system
except ImportError:
    try:
        from adapters.native_grf_tau import pack_wrench_system as _native_pack_wrench_system
    except ImportError:
        _native_pack_wrench_system = None


class OptimizedGrfTauEstimator(GrfTauEstimator):
    """Frozen GRF/tau estimator with persistent state/Jacobian workspaces."""

    def __init__(self, *args, **kwargs):
        self._workspace_ready = False
        super().__init__(*args, **kwargs)

    def reset(self):
        super().reset()
        if not self._workspace_ready:
            nv = self.model.nv
            self.jacp = np.empty((3, nv), dtype=np.float64)
            self.jacr = np.empty((3, nv), dtype=np.float64)
            self.transform = np.empty((6, 6), dtype=np.float64)
            self.rhs = np.empty(6, dtype=np.float64)
            self.wrench = np.empty((2, 6), dtype=np.float64)
            self.geom_heights = np.empty(self.point_geom_ids.shape, dtype=np.float64)
            self.geom_min = np.empty(2, dtype=np.float64)
            self.geom_max = np.empty(2, dtype=np.float64)
            self.geom_spread = np.empty(2, dtype=np.float64)
            self.geom_relative = np.empty(2, dtype=np.float64)
            self.geom_tilt = np.empty(2, dtype=np.float64)
            self.rot_ws = np.empty(9, dtype=np.float64)
            self.quat_pelvis = np.empty(4, dtype=np.float64)
            self.native_dofs = [
                np.ascontiguousarray(values, dtype=np.int32)
                for values in self.leg_dof_indices
            ]
            self.native_log_indices = [
                np.ascontiguousarray(values, dtype=np.int32)
                for values in self.leg_log_indices
            ]
            self._workspace_ready = True

    def _set_state(self, observed, with_joint_velocity=False,
                   with_base_gyro=False):
        # Same state construction as the frozen estimator, with persistent
        # quaternion/rotation buffers.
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
        rot_ws = self.rot_ws.reshape(3, 3)
        rot_wp = rot_ws @ self.site_to_pelvis.T
        mujoco.mju_mat2Quat(self.quat_pelvis, rot_wp.reshape(-1))
        self.data.qpos[3:7] = self.quat_pelvis
        self.data.qpos[self.log_to_qpos] = observed["observed_q"]
        self.data.qvel.fill(0.0)
        if with_base_gyro:
            self.data.qvel[3:6] = self.site_to_pelvis @ observed["observed_gyro"]
        if with_joint_velocity:
            self.data.qvel[self.log_to_dof] = observed["observed_dq"]
        self.data.qacc.fill(0.0)
        mujoco.mj_forward(self.model, self.data)

    def _geometry(self):
        self.geom_heights[:] = self.data.geom_xpos[self.point_geom_ids, 2]
        np.min(self.geom_heights, axis=1, out=self.geom_min)
        np.max(self.geom_heights, axis=1, out=self.geom_max)
        np.subtract(self.geom_max, self.geom_min, out=self.geom_spread)
        self.geom_relative[:] = self.geom_min - np.min(self.geom_heights)
        for foot, body_id in enumerate(self.foot_body_ids):
            z_axis = self.data.xmat[body_id].reshape(3, 3)[:, 2]
            self.geom_tilt[foot] = np.arccos(np.clip(z_axis[2], -1.0, 1.0))
        return self.geom_relative, self.geom_spread, self.geom_tilt

    def step(self, observed, timing):
        self._set_state(observed, with_joint_velocity=True)
        relative, spread, tilt = self._geometry()
        tau = np.asarray(observed["observed_tau"], dtype=np.float64)
        for foot, body_id in enumerate(self.foot_body_ids):
            self.jacp.fill(0.0)
            self.jacr.fill(0.0)
            mujoco.mj_jacBody(self.model, self.data, self.jacp, self.jacr, int(body_id))
            dofs = self.leg_dof_indices[foot]
            # Fill the fixed 6x6 system element-wise.  Advanced indexing such
            # as jacp[:, dofs].T and tau[indices] creates temporary arrays on
            # every tick; the values and ordering remain identical here.
            if _native_pack_wrench_system is not None:
                _native_pack_wrench_system(
                    self.jacp,
                    self.jacr,
                    self.native_dofs[foot],
                    self.native_log_indices[foot],
                    tau,
                    self.data.qfrc_bias,
                    self.transform,
                    self.rhs,
                )
            else:
                for column, dof in enumerate(dofs):
                    self.transform[column, :3] = self.jacp[:, dof]
                    self.transform[column, 3:] = self.jacr[:, dof]
                for row, log_index in enumerate(self.leg_log_indices[foot]):
                    self.rhs[row] = self.data.qfrc_bias[dofs[row]] - tau[log_index]
            self.wrench[foot] = np.linalg.lstsq(self.transform, self.rhs, rcond=1e-6)[0]
        raw_score = self.wrench[:, 2]
        self.filtered += self.alpha * (raw_score - self.filtered)
        support = self.tracker.update(self.filtered, np.ones(2, dtype=np.int32))
        flat = self._flat(support, spread, tilt)
        return {"support": support, "flat": flat, "score": self.filtered.copy(),
                "wrench": self.wrench, "h_rel": relative, "tilt": tilt,
                "spread": spread}


class OptimizedContactFeatureExtractor(ContactFeatureExtractor):
    """Frozen feature post-processing using the optimized GRF/tau estimator."""

    def reset(self, metadata):
        self.dt = float(metadata["simulation_dt"])
        self.estimator = OptimizedGrfTauEstimator(
            self.xml, self.spec, self.support["grf_tau"], metadata,
        )
        self.body_weight = float(
            np.sum(self.estimator.model.body_mass)
            * np.linalg.norm(self.estimator.model.opt.gravity)
        )
        self.previous_fz = np.zeros(2)
        self.short_energy = 0.0
        self.long_energy = 0.0
