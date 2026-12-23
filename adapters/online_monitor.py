"""Full Pi4 monitor tick: input gate -> P1-P6 residuals -> score -> alarm."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from adapters.input_gate import MONITOR_DT, ImuUpdateGate
from adapters.online_alarm import OnlineAlarm
from adapters.online_scorer import OnlineScorer, load_artifacts


class OnlineMonitor:
    def __init__(self, root: Path, impl: str = "fast"):
        if impl == "fast":
            from adapters.fast_pipeline import FastOnlineInvariantAdapter as Adapter
        else:
            from adapters.online_invariant_adapter import OnlineInvariantAdapter as Adapter
        artifacts = load_artifacts(root)
        self.adapter = Adapter(root=Path(root))
        self.gate = ImuUpdateGate()
        self.scorer = OnlineScorer(artifacts)
        self.alarm = OnlineAlarm(artifacts["thresholds"]["operating_points"]["primary"]["threshold"])

    def reset(self, metadata: dict[str, Any]) -> None:
        dt = float(metadata["simulation_dt"])
        if abs(dt - MONITOR_DT) > 1e-6:
            raise ValueError(f"frozen ver3.2 scores and threshold are valid only at 100 Hz, got dt={dt}")
        self.adapter.reset(metadata)
        self.gate.reset()
        self.scorer.reset(dt)
        self.alarm.reset()

    def step(self, obs: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter_ns()
        obs = self.gate.apply(obs)
        result = self.adapter.step(obs)
        t1 = time.perf_counter_ns()
        score = self.scorer.step(obs, result)
        t2 = time.perf_counter_ns()
        alarm = self.alarm.step(score["max_t"], float(obs["time"]))
        t3 = time.perf_counter_ns()
        timing = dict(result["timing_ns"], residual=t1 - t0, score=t2 - t1, alarm=t3 - t2, total=t3 - t0)
        return {**result, **score, "alarm": alarm, "timing_ns": timing}
