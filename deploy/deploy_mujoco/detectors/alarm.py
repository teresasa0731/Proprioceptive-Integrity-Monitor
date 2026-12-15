"""Reusable causal c-of-w alarm logic for invariant residuals."""
from collections import deque

import numpy as np


class COfWAlarm:
    def __init__(self, thresholds, count=3, window=10):
        self.thresholds = {str(k): float(v) for k, v in thresholds.items()}
        self.count = int(count)
        self.window = int(window)
        if not (1 <= self.count <= self.window):
            raise ValueError("alarm count must satisfy 1 <= count <= window")
        self.history = {name: deque(maxlen=self.window) for name in self.thresholds}

    def reset(self):
        for history in self.history.values():
            history.clear()

    def update(self, residuals):
        ratios = {}
        triggered = []
        for name, (value, valid) in residuals.items():
            if name not in self.thresholds:
                continue
            if valid and np.isfinite(value):
                self.history[name].append(bool(abs(value) > self.thresholds[name]))
            history = self.history[name]
            ratios[name] = float(np.mean(history)) if history else 0.0
            if valid and len(history) >= self.count and sum(history) >= self.count:
                triggered.append(name)
        return {"alarm": bool(triggered), "alarm_residuals": tuple(triggered),
                "exceedance_ratio": ratios}
