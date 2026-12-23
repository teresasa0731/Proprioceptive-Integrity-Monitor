"""Incremental causal implementation of the frozen P1 relation."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np


class OnlineP1:
    """Maintain the P1 integral and evaluate its 100 ms window at each tick."""

    def __init__(self, window_s: float = 0.1):
        self.window_s = float(window_s)

    def reset(self, metadata: dict[str, Any]) -> None:
        self.dt = float(metadata["simulation_dt"])
        capacity = max(4, int(np.ceil(self.window_s / self.dt)) + 3)
        self.time = deque(maxlen=capacity)
        self.q = deque(maxlen=capacity)
        self.cumulative = deque(maxlen=capacity)
        self.previous_dq = None
        self.current_cumulative = np.zeros(12, dtype=float)

    def step(self, obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        # The frozen relation integrates on the joint-bus timestamp.
        now = float(obs.get("txpdo.timestamp", obs["time"]))
        q_now = np.asarray(obs["txpdo.q"], dtype=float)
        dq_now = np.asarray(obs["txpdo.dq"], dtype=float)
        if self.previous_dq is not None:
            self.current_cumulative += 0.5 * (
                dq_now + self.previous_dq
            ) * (now - self.time[-1])
        self.previous_dq = dq_now.copy()
        self.time.append(now)
        self.q.append(q_now.copy())
        self.cumulative.append(self.current_cumulative.copy())

        out = np.full(12, np.nan, dtype=float)
        valid = np.zeros(12, dtype=bool)
        target = now - self.window_s
        times = np.asarray(self.time, dtype=float)
        if target < times[0]:
            return out, valid
        right = int(np.searchsorted(times, target, side="left"))
        if right == 0:
            left = right = 0
            weight = 0.0
        elif right < len(times) and times[right] == target:
            left = right
            weight = 0.0
        elif right < len(times):
            left = right - 1
            weight = (target - times[left]) / (times[right] - times[left])
        else:
            return out, valid
        if left == right:
            q_old = self.q[left]
            cumulative_old = self.cumulative[left]
        else:
            q_old = (1.0 - weight) * self.q[left] + weight * self.q[right]
            cumulative_old = ((1.0 - weight) * self.cumulative[left]
                              + weight * self.cumulative[right])
        out[:] = np.abs((q_now - q_old)
                        - (self.cumulative[-1] - cumulative_old)) / self.window_s
        valid[:] = np.isfinite(out)
        return out, valid
