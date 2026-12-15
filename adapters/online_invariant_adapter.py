"""Causal P1--P6 adapter for the Pi4 architecture test.

This file is intentionally outside ``ours/ours_ver3``.  It reuses the frozen
relation functions and adds only the online state/rolling history needed by a
100 Hz monitor.  At each call, every window contains samples up to the current
tick only; no future or ground-truth fields are used.
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np

try:
    from online_base import OnlineBaseEvaluator
except ModuleNotFoundError:
    try:
        from adapters.online_base import OnlineBaseEvaluator
    except ModuleNotFoundError:
        from replay.online_base import OnlineBaseEvaluator
try:
    from online_p1 import OnlineP1
    from online_p2 import OnlineP2
except ModuleNotFoundError:
    try:
        from adapters.online_p1 import OnlineP1
        from adapters.online_p2 import OnlineP2
    except ModuleNotFoundError:
        from replay.online_p1 import OnlineP1
        from replay.online_p2 import OnlineP2
try:
    from online_p6 import OnlineP6
except ModuleNotFoundError:
    try:
        from adapters.online_p6 import OnlineP6
    except ModuleNotFoundError:
        from replay.online_p6 import OnlineP6


class OnlineInvariantAdapter:
    """Run the frozen P3/P4/P5 path plus causal P1/P2/P6 windows."""

    def __init__(self, root: Path, p1_window_s: float = 0.1,
                 p2_window_s: float = 0.5, p6_window_s: float = 0.1):
        self.root = Path(root)
        self.p1_window_s = float(p1_window_s)
        self.p2_window_s = float(p2_window_s)
        self.p6_window_s = float(p6_window_s)
        self.generator = OnlineBaseEvaluator(root=self.root)
        # Reuse ResidualGenerator.kinematics for P6.  The generator has
        # already set qpos/qvel and called mj_forward for P3/P4 before this
        # adapter is called; P6 only consumes the resulting foot velocity.
        self.online_p6 = OnlineP6(self.generator.kinematics, window_s=self.p6_window_s)
        self.online_p1 = OnlineP1(window_s=self.p1_window_s)
        self.online_p2 = OnlineP2(window_s=self.p2_window_s)

    def reset(self, metadata: dict[str, Any]) -> None:
        self.dt = float(metadata["simulation_dt"])
        self.generator.reset(metadata)
        # generator.reset() resets the shared kinematics model used by P3/P4
        # and P6; do not create or reset a second MuJoCo model here.
        self.online_p6.reset(metadata)
        self.online_p1.reset(metadata)
        self.online_p2.reset(metadata)

    def step(self, obs: dict[str, Any]) -> dict[str, Any]:
        total_start = time.perf_counter_ns()
        base_start = total_start
        base = self.generator.step(obs)
        base_ns = time.perf_counter_ns() - base_start

        p1_start = time.perf_counter_ns()
        p1, p1_valid = self.online_p1.step(obs)
        p1_ns = time.perf_counter_ns() - p1_start

        p2_start = time.perf_counter_ns()
        p2 = self.online_p2.step(obs)
        p2_ns = time.perf_counter_ns() - p2_start

        p6_start = time.perf_counter_ns()
        p6, p6_valid = self.online_p6.step_shared(obs, base["mode_probability"])
        p6_ns = time.perf_counter_ns() - p6_start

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
            "timing_ns": {
                "base": int(base_ns),
                "p1": int(p1_ns),
                "p2": int(p2_ns),
                "p6": int(p6_ns),
                "total": int(time.perf_counter_ns() - total_start),
            },
        }
