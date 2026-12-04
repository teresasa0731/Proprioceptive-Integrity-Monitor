"""Data entry layer: what the monitor reads from an episode, and nothing more.

The monitor sees only the S0 measurement set a real controller would have:

    observed_q, observed_dq, observed_tau          joint bus (TxPDO)
    observed_gyro, observed_specific_force,
    observed_quaternion                            IMU (CAN)
    tx_timestamp, imu_timestamp, time              timing
    metadata_json: joint_mapping, simulation_dt    (joint order only)

Simulator truth (``gt_*``, ``true_*``, ``oracle_*``) and attack labels
(``anomaly_*``) are never passed to the monitor; :func:`evaluation_labels`
returns them separately for scoring only.

Episodes may be 1 kHz or 100 Hz.  The monitor runs at 100 Hz and keeps the
exact samples at t = 0.01*k (stride 10 from 1 kHz, no interpolation).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

S0_FIELDS = ("observed_q", "observed_dq", "observed_tau", "observed_gyro",
             "observed_specific_force", "observed_quaternion")
TIMING_FIELDS = ("time", "imu_timestamp")
FORBIDDEN_PREFIXES = ("gt_", "true_", "oracle_", "anomaly_")


def source_stride(path: str | Path) -> int:
    """10 for a 1 kHz episode, 1 for a 100 Hz episode; anything else is rejected."""
    with np.load(path, allow_pickle=False) as data:
        time = np.asarray(data["time"], float)
    if len(time) < 2:
        raise RuntimeError(f"cannot infer sampling rate from {path}")
    dt = float(np.median(np.diff(time)))
    if np.isclose(dt, 0.001, rtol=0.0, atol=1e-9):
        return 10
    if np.isclose(dt, 0.01, rtol=0.0, atol=1e-9):
        return 1
    raise RuntimeError(f"unsupported time grid in {path}: dt={dt!r}")


def check_episode(path: str | Path) -> None:
    """Fail early if the episode lacks an S0 field the monitor needs."""
    with np.load(path, allow_pickle=False) as data:
        missing = [k for k in (*S0_FIELDS, *TIMING_FIELDS, "metadata_json") if k not in data.files]
        if missing:
            raise KeyError(f"{path}: missing monitor inputs {missing}")
        metadata = json.loads(str(data["metadata_json"].item()))
    if "joint_mapping" not in metadata:
        raise KeyError(f"{path}: metadata has no joint_mapping")


@dataclass
class Observations:
    """100 Hz S0 stream of one episode, for sample-by-sample (online) use."""
    time: np.ndarray
    arrays: dict[str, np.ndarray]
    imu_timestamp: np.ndarray
    tx_timestamp: np.ndarray
    metadata: dict

    def __len__(self) -> int:
        return len(self.time)

    def sample(self, k: int) -> dict[str, np.ndarray]:
        return {name: values[k] for name, values in self.arrays.items()}


def load_observations(path: str | Path) -> Observations:
    stride = source_stride(path)
    selected = slice(stride - 1, None, stride)
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: np.asarray(data[name][selected], float) for name in S0_FIELDS}
        time = np.asarray(data["time"][selected], float)
        imu = np.asarray(data["imu_timestamp"][selected], float)
        tx = np.asarray((data["tx_timestamp"] if "tx_timestamp" in data.files
                         else data["time"])[selected], float)
        metadata = json.loads(str(data["metadata_json"].item()))
    metadata["simulation_dt"] = float(np.median(np.diff(time)))
    return Observations(time, arrays, imu, tx, metadata)


def evaluation_labels(path: str | Path) -> dict:
    """Ground truth used only to *evaluate* the monitor (never as input)."""
    stride = source_stride(path)
    selected = slice(stride - 1, None, stride)
    out: dict = {}
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata_json"].item()))
        if "anomaly_active" in data.files:
            active = np.asarray(data["anomaly_active"][selected], bool)
            out["anomaly_active"] = active
            if active.ndim > 1:
                active = active.any(axis=tuple(range(1, active.ndim)))
            onset = np.flatnonzero(active)
            out["attack_onset_s"] = float(np.asarray(data["time"][selected])[onset[0]]) if len(onset) else None
        if "fall" in data.files:
            fall = np.asarray(data["fall"][selected], bool)
            index = np.flatnonzero(fall)
            out["fall_time_s"] = float(np.asarray(data["time"][selected])[index[0]]) if len(index) else None
        if "gt_contact" in data.files:
            out["gt_contact"] = np.asarray(data["gt_contact"][selected], bool)
    injection = metadata.get("injection") or {}
    spec = injection.get("step47_spec") if isinstance(injection, dict) else None
    if spec:
        out["attack"] = {"code": spec.get("code"), "family": spec.get("family"),
                         "t0": spec.get("t0"), "duration": spec.get("duration")}
    out["termination_reason"] = metadata.get("termination_reason")
    return out


# ------------------------------------------------- 100 Hz grid of a residual bank
def validate_bank_grid(path: Path) -> None:
    with np.load(path, allow_pickle=False) as data:
        time = np.asarray(data["time"], float)
    if not len(time) or not np.isclose(time[0], 0.01, rtol=0.0, atol=1e-12):
        raise RuntimeError(f"bank does not start at 0.01 s: {path}")
    if len(time) > 1 and not np.allclose(np.diff(time), 0.01, rtol=0.0, atol=1e-12):
        raise RuntimeError(f"bank is not on the 100 Hz grid: {path}")


def trim_terminal_partial(path: Path, source: Path) -> dict | None:
    """Drop one terminal short interval (episode ended between 100 Hz ticks)."""
    with np.load(path, allow_pickle=False) as data:
        payload = {key: np.asarray(data[key]) for key in data.files}
    time = np.asarray(payload["time"], float)
    if not len(time) or not np.isclose(time[0], 0.01, rtol=0.0, atol=1e-12):
        raise RuntimeError(f"bank does not start at 0.01 s: {path}")
    bad = np.flatnonzero(~np.isclose(np.diff(time), 0.01, rtol=0.0, atol=1e-12))
    if not len(bad):
        return None
    if len(bad) != 1 or int(bad[0]) != len(time) - 2:
        raise RuntimeError(f"non-terminal or multiple irregular intervals: {path}")
    interval = float(time[-1] - time[-2])
    if not (0.0 < interval < 0.01):
        raise RuntimeError(f"terminal interval is not a positive partial interval: {path}")
    with np.load(source, allow_pickle=False) as raw:
        fell = bool("fall" in raw.files and np.any(np.asarray(raw["fall"], bool)))
    record = {"episode": source.name, "dropped_time_s": float(time[-1]),
              "terminal_interval_s": interval, "early_termination": int(fell),
              "termination_reason": "fall" if fell else "terminal_partial"}
    n = len(time)
    for key, value in list(payload.items()):
        if value.ndim and value.shape[0] == n:
            payload[key] = value[:-1]
    payload["terminal_trimmed"] = np.asarray(True)
    payload["terminal_trim_metadata"] = np.asarray(json.dumps(record, sort_keys=True))
    np.savez_compressed(path, **payload)
    return record
