"""Frozen five-of-five persistence and one-second refractory alarm layer."""
from __future__ import annotations

import numpy as np


def five_of_five(score: np.ndarray, valid: np.ndarray, threshold: float) -> np.ndarray:
    exceed = valid & np.isfinite(score) & (score > threshold)
    output = exceed.copy()
    output[:4] = False
    for lag in range(1, 5):
        output[4:] &= exceed[4 - lag:len(exceed) - lag]
    return output


def refractory_events(sample_alarm: np.ndarray, time: np.ndarray,
                      seconds: float = 1.0) -> np.ndarray:
    onset = np.flatnonzero(sample_alarm & ~np.r_[False, sample_alarm[:-1]])
    accepted: list[int] = []
    last = -np.inf
    for index in onset:
        if time[index] - last >= seconds:
            accepted.append(int(index))
            last = float(time[index])
    return np.asarray(accepted, np.int64)


def alarm_events(score: np.ndarray, time: np.ndarray, threshold: float) -> np.ndarray:
    score = np.asarray(score, float)
    time = np.asarray(time, float)
    return refractory_events(five_of_five(score, np.isfinite(score), float(threshold)),
                             time, 1.0)


def calibrate_threshold(series: list[tuple[np.ndarray, np.ndarray]], target: float,
                        hours: float) -> dict:
    values = np.concatenate([score[np.isfinite(score)] for score, _ in series])
    low, high = float(values.min()), float(values.max() + 1e-12)
    limit = int(np.floor(target * hours + 1e-12))
    for _ in range(48):
        middle = (low + high) / 2
        count = sum(len(alarm_events(score, time, middle)) for score, time in series)
        if count <= limit:
            high = middle
        else:
            low = middle
    count = sum(len(alarm_events(score, time, high)) for score, time in series)
    return {"threshold": high, "events": count, "hours": hours,
            "far_per_hour": count / hours, "budget": target}


threshold = calibrate_threshold

__all__ = ["alarm_events", "calibrate_threshold", "five_of_five",
           "refractory_events", "threshold"]
