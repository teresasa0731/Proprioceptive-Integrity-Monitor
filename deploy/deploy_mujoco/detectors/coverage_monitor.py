from collections import deque

import numpy as np


class GatingCoverageMonitor:
    """Causal integrity monitor for unexpectedly suppressed flat gating."""

    def __init__(self, config, dt):
        self.expected = {str(k): float(v) for k, v in config["expected_any_flat"].items()}
        self.window_steps = max(1, int(np.ceil(config["window_ms"] * 1e-3 / dt)))
        self.minimum_ratio = float(config["minimum_expected_ratio"])
        self.max_closed_steps = max(
            1, int(np.ceil(config["max_continuous_closed_ms"] * 1e-3 / dt))
        )
        self.reset()

    def reset(self):
        self.scenario = None
        self.history = deque(maxlen=getattr(self, "window_steps", 1))
        self.closed_steps = 0

    def step(self, flat, scenario):
        flat = np.asarray(flat, dtype=np.bool_)
        if flat.shape != (2,):
            raise ValueError("coverage monitor expects flat with shape (2,)")
        scenario = str(scenario)
        if scenario not in self.expected:
            raise KeyError(f"no coverage baseline for scenario {scenario}")
        if scenario != self.scenario:
            self.scenario = scenario
            self.history.clear()
            self.closed_steps = 0
        any_valid = bool(np.any(flat))
        self.history.append(any_valid)
        self.closed_steps = 0 if any_valid else self.closed_steps + 1
        coverage = float(np.mean(self.history))
        window_ready = len(self.history) == self.window_steps
        low_coverage = window_ready and coverage < self.expected[scenario] * self.minimum_ratio
        continuously_closed = self.closed_steps >= self.max_closed_steps
        return {
            "coverage": np.float64(coverage),
            "window_ready": np.bool_(window_ready),
            "suppression": np.bool_(low_coverage or continuously_closed),
            "low_coverage": np.bool_(low_coverage),
            "continuously_closed": np.bool_(continuously_closed),
            "closed_steps": np.int64(self.closed_steps),
        }
