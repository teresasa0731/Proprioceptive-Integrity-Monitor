"""Incremental causal implementation of the frozen P2 relation."""

from __future__ import annotations

from typing import Any

import numpy as np

from ours.ours_ver3_2.model.math3d import (
    quat_exp, quat_inverse, quat_log, quat_multiply,
)


class OnlineP2:
    """Maintain measured/predicted attitude history without array rebuilding."""

    def __init__(self, window_s: float = 0.5):
        self.window_s = float(window_s)

    def reset(self, metadata: dict[str, Any]) -> None:
        self.dt = float(metadata["simulation_dt"])
        self.capacity = max(8, int(np.ceil(self.window_s / self.dt)) + 4)
        self.times = np.empty(self.capacity, dtype=float)
        self.quaternions = np.empty((self.capacity, 4), dtype=float)
        self.predicted = np.empty((self.capacity, 4), dtype=float)
        self.count = 0
        self.previous_gyro = None
        self.previous_quaternion = None

    @property
    def size(self) -> int:
        return min(self.count, self.capacity)

    def _physical(self, logical: int) -> int:
        first = max(0, self.count - self.capacity)
        return (first + logical) % self.capacity

    def step(self, obs: dict[str, Any]) -> np.ndarray:
        now = float(obs.get("can.timestamp", obs["time"]))
        quaternion = np.asarray(obs["can.quaternion"], dtype=float).copy()
        quaternion /= max(float(np.linalg.norm(quaternion)), 1e-15)
        gyro = np.asarray(obs["can.gyro"], dtype=float)
        # Frozen relation: a repeated or backward IMU stamp starts a new segment.
        if self.count and now <= self.times[self._physical(self.size - 1)]:
            self.count = 0
            self.previous_gyro = None
        if self.previous_quaternion is not None:
            if float(self.previous_quaternion @ quaternion) < 0:
                quaternion = -quaternion
        if self.previous_gyro is None:
            predicted = np.array([1.0, 0.0, 0.0, 0.0])
        else:
            previous = self._physical(self.size - 1)
            predicted = quat_multiply(
                self.predicted[previous],
                quat_exp(0.5 * (self.previous_gyro + gyro)
                         * (now - self.times[previous])),
            )
            predicted /= max(float(np.linalg.norm(predicted)), 1e-15)

        physical = self.count % self.capacity
        self.times[physical] = now
        self.quaternions[physical] = quaternion
        self.predicted[physical] = predicted
        self.count += 1
        self.previous_quaternion = quaternion.copy()
        self.previous_gyro = gyro.copy()

        out = np.full(3, np.nan, dtype=float)
        target = now - self.window_s
        size = self.size
        start = -1
        for logical in range(size):
            if self.times[self._physical(logical)] >= target:
                start = logical
                break
        if start < 0 or start >= size - 1:
            return out
        start_physical = self._physical(start)
        now_physical = self._physical(size - 1)
        elapsed = now - self.times[start_physical]
        if elapsed < 0.8 * self.window_s:
            return out
        measured = quat_multiply(
            quat_inverse(self.quaternions[start_physical]),
            self.quaternions[now_physical],
        )
        integrated = quat_multiply(
            quat_inverse(self.predicted[start_physical]),
            self.predicted[now_physical],
        )
        out[:] = np.abs(quat_log(
            quat_multiply(quat_inverse(integrated), measured)
        )) / elapsed
        return out
