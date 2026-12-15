"""Deterministic, metadata-serializable command schedules for Step 28."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


STATIC_COMMANDS = {
    "in_place": (0.0, 0.0, 0.0),
    "forward_slow": (0.2, 0.0, 0.0),
    "forward_fast": (0.8, 0.0, 0.0),
    "backward": (-0.3, 0.0, 0.0),
    "lateral_left": (0.0, 0.3, 0.0),
    "lateral_right": (0.0, -0.3, 0.0),
    "turn_left": (0.4, 0.0, 0.5),
    "turn_right": (0.4, 0.0, -0.5),
    "turn_in_place": (0.0, 0.0, 0.5),
}
SEGMENT_TYPES = tuple(STATIC_COMMANDS) + ("accelerate", "decelerate")


def intrinsic_command(kind: str, progress: float) -> np.ndarray:
    progress = float(np.clip(progress, 0.0, 1.0))
    if kind == "accelerate":
        return np.array((0.2 + 0.6 * progress, 0.0, 0.0), np.float32)
    if kind == "decelerate":
        return np.array((0.8 - 0.6 * progress, 0.0, 0.0), np.float32)
    return np.asarray(STATIC_COMMANDS[kind], np.float32)


def endpoint(kind: str, at_end: bool) -> np.ndarray:
    return intrinsic_command(kind, 1.0 if at_end else 0.0)


class CommandSchedule:
    def __init__(self, payload: dict, source_path: Path | None = None):
        self.payload = payload
        self.source_path = source_path
        self.segments = payload["segments"]
        self.ramp_s = float(payload["ramp_s"])
        if len(self.segments) < 7:
            raise ValueError("Step-28 schedules require at least seven segments")

    @classmethod
    def from_file(cls, path: Path, seed: int):
        path = Path(path)
        document = json.loads(path.read_text())
        by_seed = {int(item["seed"]): item for item in document["episodes"]}
        if int(seed) not in by_seed:
            raise KeyError(f"schedule {path} has no seed {seed}")
        return cls(by_seed[int(seed)], path)

    def command(self, sim_time: float):
        t = float(sim_time)
        index = next((i for i, segment in enumerate(self.segments)
                      if t < float(segment["end_s"])), len(self.segments) - 1)
        segment = self.segments[index]
        start, end = float(segment["start_s"]), float(segment["end_s"])
        progress = (t - start) / max(end - start, np.finfo(float).eps)
        target = intrinsic_command(segment["type"], progress)
        if index and t < start + self.ramp_s:
            previous = endpoint(self.segments[index - 1]["type"], True)
            blend = np.clip((t - start) / self.ramp_s, 0.0, 1.0)
            target = (1.0 - blend) * previous + blend * target
        label = str(segment.get("mode", segment["type"]))
        return label, np.asarray(target, np.float32)
