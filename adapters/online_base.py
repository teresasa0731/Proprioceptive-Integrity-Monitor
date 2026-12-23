"""Optimized online P3/P4/P5 base path for the Pi4 architecture test.

This is deliberately outside ``ours/ours_ver3_2``.  Contact extraction and the
HSMM use the frozen ver3.2 implementations (ver3.2 = ver3.1 + P5 window fix).  The kinematics portion is
written here only to share one MuJoCo Jacobian evaluation between P3 and P4.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ours.ours_ver3_2.contact.hsmm import CoupledContactHSMM
from ours.ours_ver3_2.model.robot import RobotModel
from ours.ours_ver3_2.relations.p5_swing_momentum import residual as p5_residual
from ours.ours_ver3_2.pipeline.build_residuals import (
    MODE_LOADED,
    UNIQUE_LOADED,
    load_contact_model,
)

try:
    from shared_mujoco import SharedMujocoEvaluation
except ModuleNotFoundError:
    try:
        from adapters.shared_mujoco import SharedMujocoEvaluation
    except ModuleNotFoundError:
        from replay.shared_mujoco import SharedMujocoEvaluation
try:
    from optimized_contact import OptimizedContactFeatureExtractor
except ModuleNotFoundError:
    try:
        from adapters.optimized_contact import OptimizedContactFeatureExtractor
    except ModuleNotFoundError:
        from replay.optimized_contact import OptimizedContactFeatureExtractor


class OnlineBaseEvaluator:
    """Frozen contact/HSMM semantics with shared P3/P4 MuJoCo evaluation."""

    def __init__(self, root: Path):
        self.root = Path(root)
        emission, exits = load_contact_model()
        self.features = OptimizedContactFeatureExtractor(self.root)
        self.filter = CoupledContactHSMM(emission, exit_probability=exits)
        self.kinematics = RobotModel()
        self.shared = SharedMujocoEvaluation(self.kinematics)
        self.momentum = [RobotModel(), RobotModel()]
        self.transition_exclusion_s = 0.1

    def reset(self, metadata: dict[str, Any]) -> None:
        self.features.reset(metadata)
        self.filter.reset()
        self.kinematics.reset(metadata)
        self.shared.reset()
        for robot in self.momentum:
            robot.reset(metadata)
        self.previous_loaded = None
        self.exclude_until = np.full(2, -np.inf)
        self.previous_imu = None

    def step(self, obs: dict[str, Any]) -> dict[str, Any]:
        # ver3.2: P5 consumes the IMU timestamp delta between monitor ticks,
        # computed exactly as in ours_ver3_2.pipeline.build_residuals.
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

        self.kinematics.set_state(obs)
        p3, p4 = self.shared.evaluate_p3_p4()

        collapsed = np.asarray((mode[0], mode[1] + mode[3], mode[2]))
        candidate = np.full((3, 2), np.nan)
        for index, hypothesis in enumerate((0, 2)):
            robot = self.momentum[index]
            robot.set_state(obs)
            candidate[hypothesis] = p5_residual(
                robot, obs, touchdown, loaded, UNIQUE_LOADED[hypothesis]
            )
        eligibility = (~UNIQUE_LOADED).astype(float)
        weights = collapsed[:, None] * eligibility
        finite = np.isfinite(candidate)
        denominator = np.where(finite, weights, 0).sum(axis=0)
        numerator = np.sum(np.where(finite, candidate, 0) * weights, axis=0)
        p5 = np.divide(
            numerator,
            denominator,
            out=np.full(2, np.nan),
            where=denominator > 1e-8,
        )
        p5[loaded | (now <= self.exclude_until + 1e-12)] = np.nan
        return {
            "mode_probability": mode,
            "mode_surprise": surprise,
            "p3": p3.copy(),
            "p4": p4.copy(),
            "p5": p5,
        }
