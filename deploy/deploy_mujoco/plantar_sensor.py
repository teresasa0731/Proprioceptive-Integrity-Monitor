"""Causal simulated plantar-force and binary-contact sensor.

The module deliberately separates MuJoCo contact truth from the signal made
available to an S1/S2 detector.  It never reads a contact flag: binary contact
is derived exclusively from the delayed, noisy four-taxel force measurement.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PlantarReading:
    force: np.ndarray
    total_force: np.ndarray
    cop: np.ndarray
    cop_valid: np.ndarray
    contact: np.ndarray


class _ForceContactTracker:
    def __init__(self, on_n: float, off_n: float, min_dwell_steps: int):
        if not on_n > off_n >= 0.0:
            raise ValueError("contact thresholds must satisfy on > off >= 0")
        if min_dwell_steps < 1:
            raise ValueError("min_dwell_steps must be positive")
        self.on_n = float(on_n)
        self.off_n = float(off_n)
        self.min_dwell_steps = int(min_dwell_steps)
        self.state = np.zeros(2, dtype=np.bool_)
        self.age = np.full(2, self.min_dwell_steps, dtype=np.int64)

    def update(self, total_force: np.ndarray) -> np.ndarray:
        total_force = np.asarray(total_force, dtype=np.float64)
        for foot in range(2):
            desired = (total_force[foot] >= self.off_n if self.state[foot]
                       else total_force[foot] > self.on_n)
            if desired != self.state[foot] and self.age[foot] >= self.min_dwell_steps:
                self.state[foot] = desired
                self.age[foot] = 0
            self.age[foot] += 1
        return self.state.copy()


class PlantarSensor:
    """Eight-channel force array: four normal-force taxels per foot."""

    def __init__(self, dt: float, config: dict, point_xy: np.ndarray,
                 rng: np.random.Generator):
        self.dt = float(dt)
        self.config = dict(config)
        self.point_xy = np.asarray(point_xy, dtype=np.float64)
        if self.point_xy.shape != (2, 4, 2):
            raise ValueError("point_xy must have shape (2, 4, 2)")
        self.rng = rng
        self.noise_abs_n = float(config.get("noise_abs_n", 0.5))
        self.noise_rel = float(config.get("noise_rel", 0.01))
        self.resolution_n = float(config.get("resolution_n", 0.1))
        self.force_floor_n = float(config.get("force_floor_n", 0.0))
        self.delay_steps = max(0, int(round(
            float(config.get("delay_ms", 2.0)) * 1e-3 / self.dt
        )))
        self.queue = deque(maxlen=self.delay_steps + 1)
        dwell_steps = max(1, int(round(
            float(config.get("contact_min_dwell_ms", 5.0)) * 1e-3 / self.dt
        )))
        self.contact_tracker = _ForceContactTracker(
            float(config.get("contact_on_n", 15.0)),
            float(config.get("contact_off_n", 8.0)),
            dwell_steps,
        )
        self.cop_min_load_n = float(config.get("cop_min_load_n", 15.0))

    def update(self, true_point_normal_force: np.ndarray) -> PlantarReading:
        truth = np.maximum(
            np.asarray(true_point_normal_force, dtype=np.float64), 0.0
        )
        if truth.shape != (2, 4):
            raise ValueError("true_point_normal_force must have shape (2, 4)")
        sigma = self.noise_abs_n + self.noise_rel * truth
        measured = np.maximum(truth + self.rng.normal(0.0, sigma), self.force_floor_n)
        if self.resolution_n > 0.0:
            measured = np.round(measured / self.resolution_n) * self.resolution_n
        self.queue.append(measured.copy())
        if len(self.queue) <= self.delay_steps:
            delayed = np.zeros((2, 4), dtype=np.float64)
        else:
            delayed = self.queue[0].copy()

        total = delayed.sum(axis=1)
        valid = total >= self.cop_min_load_n
        cop = np.zeros((2, 2), dtype=np.float64)
        for foot in range(2):
            if valid[foot]:
                cop[foot] = (
                    delayed[foot, :, None] * self.point_xy[foot]
                ).sum(axis=0) / total[foot]
        contact = self.contact_tracker.update(total)
        return PlantarReading(delayed, total, cop, valid, contact)

