"""Causal P1--P6 adapter for the Pi4 architecture test.

This file is intentionally outside ``ours/ours_ver3``.  It reuses the frozen
relation functions and adds only the online state/rolling history needed by a
100 Hz monitor.  At each call, every window contains samples up to the current
tick only; no future or ground-truth fields are used.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from ours.ours_ver3.model.robot import RobotModel
from ours.ours_ver3.pipeline.build_residuals import ResidualGenerator
from ours.ours_ver3.relations.p1_joint_kinematics import residual as p1_residual
from ours.ours_ver3.relations.p2_attitude_gyro import residual as p2_residual
from ours.ours_ver3.relations.p6_velocity_closure import episode as p6_episode


class OnlineInvariantAdapter:
    """Run the frozen P3/P4/P5 path plus causal P1/P2/P6 windows."""

    def __init__(self, root: Path, p1_window_s: float = 0.1,
                 p2_window_s: float = 0.5, p6_window_s: float = 0.1):
        self.root = Path(root)
        self.p1_window_s = float(p1_window_s)
        self.p2_window_s = float(p2_window_s)
        self.p6_window_s = float(p6_window_s)
        self.generator = ResidualGenerator(root=self.root)
        self.p6_robot = RobotModel()

    def reset(self, metadata: dict[str, Any]) -> None:
        self.dt = float(metadata["simulation_dt"])
        self.generator.reset(metadata)
        self.p6_robot.reset(metadata)
        # Keep enough history for P2 plus interpolation margin.
        capacity = max(8, int(np.ceil(self.p2_window_s / self.dt)) + 4)
        self.history = {
            "time": deque(maxlen=capacity),
            "q": deque(maxlen=capacity),
            "dq": deque(maxlen=capacity),
            "quat": deque(maxlen=capacity),
            "gyro": deque(maxlen=capacity),
            "force": deque(maxlen=capacity),
            "mode": deque(maxlen=capacity),
        }

    def _append(self, obs: dict[str, Any], mode: np.ndarray) -> None:
        h = self.history
        h["time"].append(float(obs["time"]))
        h["q"].append(np.asarray(obs["txpdo.q"], dtype=float).copy())
        h["dq"].append(np.asarray(obs["txpdo.dq"], dtype=float).copy())
        h["quat"].append(np.asarray(obs["can.quaternion"], dtype=float).copy())
        h["gyro"].append(np.asarray(obs["can.gyro"], dtype=float).copy())
        h["force"].append(np.asarray(obs["can.specific_force"], dtype=float).copy())
        h["mode"].append(np.asarray(mode, dtype=float).copy())

    def step(self, obs: dict[str, Any]) -> dict[str, Any]:
        base = self.generator.step(obs)
        self._append(obs, base["mode_probability"])
        h = self.history
        t = np.asarray(h["time"], dtype=float)
        q = np.asarray(h["q"], dtype=float)
        dq = np.asarray(h["dq"], dtype=float)
        quat = np.asarray(h["quat"], dtype=float)
        gyro = np.asarray(h["gyro"], dtype=float)
        force = np.asarray(h["force"], dtype=float)
        mode = np.asarray(h["mode"], dtype=float)

        p1 = np.full(12, np.nan)
        p1_valid = np.zeros(12, dtype=bool)
        if len(t) >= 2:
            values, valid = p1_residual(q, dq, t, window_s=self.p1_window_s)
            p1, p1_valid = values[-1], valid[-1]

        p2 = np.full(3, np.nan)
        if len(t) >= 2:
            # The replay presents the newest 400 Hz IMU packet at each 100 Hz
            # monitor tick, so the monitor-time history is used here.
            p2_values = p2_residual(quat, gyro, t, window_s=self.p2_window_s)
            p2 = p2_values[-1]

        p6 = np.full(6, np.nan)
        p6_valid = np.zeros(6, dtype=bool)
        if len(t) >= 2:
            values, valid = p6_episode(
                self.p6_robot, t, q, dq, quat, force, mode,
                window_s=self.p6_window_s,
            )
            p6, p6_valid = values[-1], valid[-1]

        residual = np.concatenate((p1, p2, base["p3"], base["p4"], base["p5"], p6))
        valid = np.concatenate((p1_valid, np.isfinite(p2), np.isfinite(base["p3"]),
                                np.isfinite(base["p4"]), np.isfinite(base["p5"]), p6_valid))
        return {
            **base,
            "p1": p1,
            "p1_valid": p1_valid,
            "p2": p2,
            "p6": p6,
            "p6_valid": p6_valid,
            "residual": residual,
            "valid": valid,
        }
