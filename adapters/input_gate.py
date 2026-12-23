"""Input decisions for the online monitor: which samples, and is the IMU new.

Both must match the frozen offline pipeline
(``ours.ours_ver3_2.pipeline.build_residuals.residual_bank``):

* 1 kHz recordings use sampling phase 9 (``[9::10]`` -> t = 0.010, 0.020, ...);
  100 Hz recordings are consumed in full.
* The IMU counts as updated when its timestamp differs from the one seen at
  the *previous monitor tick*.  The recorded ``imu_updated`` flag only says
  whether a packet arrived in that single 1 ms step, so reading it at 100 Hz
  can miss every packet.
"""

from __future__ import annotations

from typing import Any

import numpy as np

MONITOR_DT = 0.01


def infer_physics_hz(time: np.ndarray) -> float:
    dt = float(np.median(np.diff(np.asarray(time, dtype=float))))
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError(f"invalid time grid: median dt={dt!r}")
    return 1.0 / dt


def monitor_indices(time: np.ndarray, monitor_hz: float,
                    physics_hz: float | None = None) -> tuple[np.ndarray, float, int]:
    """Return (sample indices, input rate, stride), rejecting a wrong rate."""
    actual = infer_physics_hz(time)
    if physics_hz is not None and not np.isclose(physics_hz, actual, rtol=1e-3, atol=0):
        raise ValueError(
            f"--physics-hz {physics_hz:g} does not match the recording, which is "
            f"{actual:g} Hz; omit --physics-hz to use the detected rate"
        )
    ratio = actual / float(monitor_hz)
    stride = int(round(ratio))
    if stride < 1 or not np.isclose(ratio, stride, rtol=1e-3, atol=0):
        raise ValueError(f"input rate {actual:g} Hz is not an integer multiple of {monitor_hz:g} Hz")
    return np.arange(stride - 1, len(time), stride, dtype=np.int64), actual, stride


class ImuUpdateGate:
    """Decide ``can.updated`` from consecutive monitor-tick timestamps."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.previous = None

    def apply(self, obs: dict[str, Any]) -> dict[str, Any]:
        stamp = float(obs["can.timestamp"])
        out = dict(obs)
        out["can.updated"] = self.previous is None or stamp != self.previous
        self.previous = stamp
        return out
