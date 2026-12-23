"""Incremental causal implementation of the frozen P6 velocity closure."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from ours.ours_ver3_2.model.math3d import quat_to_matrix
from ours.ours_ver3_2.model.robot import RobotModel
try:
    from shared_mujoco import SharedMujocoEvaluation
except ModuleNotFoundError:
    try:
        from adapters.shared_mujoco import SharedMujocoEvaluation
    except ModuleNotFoundError:
        from replay.shared_mujoco import SharedMujocoEvaluation


class OnlineP6:
    """Compute P6 with fixed-size buffers and one Jacobian workspace."""

    def __init__(self, robot: RobotModel, window_s: float = 0.1,
                 min_contact: float = 0.1):
        self.robot = robot
        self.shared = SharedMujocoEvaluation(robot)
        self.window_s = float(window_s)
        self.min_contact = float(min_contact)

    def reset(self, metadata: dict[str, Any]) -> None:
        self.dt = float(metadata["simulation_dt"])
        self.capacity = max(4, int(np.ceil(self.window_s / self.dt)) + 3)
        self.times = np.empty(self.capacity, dtype=float)
        self.velocities = np.empty((self.capacity, 2, 3), dtype=float)
        self.cumulatives = np.empty((self.capacity, 3), dtype=float)
        self.contacts = np.empty((self.capacity, 2), dtype=float)
        self.count = 0
        self.previous_acc = None
        self.current_cumulative = np.zeros(3, dtype=float)
        self.gravity = np.asarray(self.robot.model.opt.gravity, dtype=float).copy()
        self.shared.reset()

    @property
    def size(self) -> int:
        return min(self.count, self.capacity)

    def _physical(self, logical: int) -> int:
        first = max(0, self.count - self.capacity)
        return (first + logical) % self.capacity

    def _foot_velocity(self) -> np.ndarray:
        return self.shared.update_foot_velocity()

    def step_shared(self, obs: dict[str, Any], mode_probability: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Consume the generator's already-forwarded kinematics state.

        ``obs`` is still used for the IMU integration.  No qpos/qvel write or
        ``mj_forward`` is performed here; the shared generator model is the
        source of the foot velocity.
        """
        velocity = self.shared.update_foot_velocity()
        return self._finish_step(obs, mode_probability, velocity)

    def step(self, obs: dict[str, Any], mode_probability: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.robot.set_state({
            "txpdo.q": obs["txpdo.q"],
            "txpdo.dq": obs["txpdo.dq"],
            "can.gyro": np.zeros(3),
            "can.quaternion": obs["can.quaternion"],
        })
        velocity = self._foot_velocity()
        return self._finish_step(obs, mode_probability, velocity)

    def _finish_step(self, obs: dict[str, Any], mode_probability: np.ndarray,
                     velocity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        acceleration = quat_to_matrix(obs["can.quaternion"]) @ np.asarray(
            obs["can.specific_force"], dtype=float
        ) + self.gravity
        now = float(obs["time"])

        if self.previous_acc is not None:
            previous_time = self.times[self._physical(self.size - 1)]
            self.current_cumulative += 0.5 * (
                acceleration + self.previous_acc
            ) * (now - previous_time)
        self.previous_acc = acceleration.copy()

        mode = np.asarray(mode_probability, dtype=float)
        contact_left = mode[0] + mode[1] + mode[3]
        contact_right = mode[2] + mode[1] + mode[3]
        physical = self.count % self.capacity
        self.times[physical] = now
        self.velocities[physical] = velocity
        self.cumulatives[physical] = self.current_cumulative
        self.contacts[physical] = (contact_left, contact_right)
        self.count += 1

        out = np.full(6, np.nan, dtype=float)
        valid = np.zeros(6, dtype=bool)
        size = self.size
        target = now - self.window_s
        left = -1
        for logical in range(size):
            if self.times[self._physical(logical)] >= target:
                left = logical
                break
        if left < 0 or left >= size - 1:
            return out, valid
        old_time = self.times[self._physical(left)]
        if abs(old_time - target) > max(0.015, self.dt * 1.5):
            return out, valid

        now_physical = self._physical(size - 1)
        old_physical = self._physical(left)
        current_velocity = self.velocities[now_physical]
        old_velocity = self.velocities[old_physical]
        current_cumulative = self.cumulatives[now_physical]
        old_cumulative = self.cumulatives[old_physical]
        for foot in range(2):
            supported = True
            for logical in range(left, size):
                if self.contacts[self._physical(logical), foot] <= self.min_contact:
                    supported = False
                    break
            if not supported:
                continue
            value = np.abs(
                current_cumulative - old_cumulative
                + current_velocity[foot] - old_velocity[foot]
            )
            sl = slice(3 * foot, 3 * foot + 3)
            out[sl] = value
            valid[sl] = np.isfinite(value)
        return out, valid
