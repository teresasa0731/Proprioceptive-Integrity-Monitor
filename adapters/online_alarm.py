"""One-tick version of ``ours_ver3_2.decision.alarm`` (5/5 + 1 s refractory)."""

from __future__ import annotations

import numpy as np


class OnlineAlarm:
    def __init__(self, threshold: float, persistence: int = 5, refractory_s: float = 1.0):
        self.threshold = float(threshold)
        self.persistence = int(persistence)
        self.refractory_s = float(refractory_s)
        self.reset()

    def reset(self) -> None:
        self.consecutive = 0
        self.active = False
        self.last_event = -np.inf

    def step(self, max_t: float, time: float) -> dict[str, bool]:
        """``active``: 5/5 holds now.  ``event``: a new alarm is raised now."""
        exceed = bool(np.isfinite(max_t) and max_t > self.threshold)
        self.consecutive = self.consecutive + 1 if exceed else 0
        active = self.consecutive >= self.persistence
        event = active and not self.active and time - self.last_event >= self.refractory_s
        if event:
            self.last_event = float(time)
        self.active = active
        return {"exceed": exceed, "active": active, "event": event}
