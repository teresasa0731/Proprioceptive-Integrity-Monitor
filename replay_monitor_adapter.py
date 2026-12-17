#!/usr/bin/env python3
"""Replay an NPZ recording through the causal ver3.1 residual adapter.

This is the bridge between ``replay_npz.py`` and the frozen monitor code.  It
does not use PyTorch and it deliberately feeds only observed quantities to the
monitor.  Ground-truth/contact labels and injection annotations are never
passed to the adapter.

The input stream remains 1 kHz, while the monitor is scheduled at 100 Hz by
default.  This matches the intended architecture: sensor ingestion is fast,
monitor evaluation is slower.

The adapter now emits causal P1--P6 residuals.  It is still a residual/timing
benchmark, not the final frozen score/alarm fusion executable.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


REQUIRED = (
    "time",
    "observed_q",
    "observed_dq",
    "observed_tau",
    "observed_gyro",
    "observed_specific_force",
    "observed_quaternion",
    "imu_timestamp",
)

PI4_BUNDLE_ROOT = Path("/home/r13921090/humanoid_monitor/pi_realtime_bundle")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="recorded input .npz")
    parser.add_argument(
        "--output", type=Path,
        help="summary JSON (default: <input>.monitor.summary.json)",
    )
    parser.add_argument(
        "--trace", type=Path,
        help="optional per-tick CSV trace",
    )
    parser.add_argument(
        "--repo-root", type=Path,
        help="repository/bundle root containing ours/ and resources/",
    )
    parser.add_argument(
        "--realtime", action="store_true",
        help="pace the replay at the recorded 1 kHz schedule",
    )
    parser.add_argument("--physics-hz", type=float, default=1000.0)
    parser.add_argument(
        "--monitor-hz", type=float, default=100.0,
        help="monitor evaluation rate; input remains physics-hz (default: 100 Hz)",
    )
    parser.add_argument(
        "--deadline-ms", type=float, default=10.0,
        help="monitor deadline in milliseconds (default: 10 ms at 100 Hz)",
    )
    parser.add_argument("--sleep-margin-us", type=int, default=100)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument(
        "--impl", choices=("fast", "reference"), default="fast",
        help="fast: kinematics-only MuJoCo stages (adapters/fast_pipeline.py, "
             "verified equal by verify_fast_pipeline.py); reference: previous "
             "full mj_forward path",
    )
    return parser.parse_args()


def locate_root(requested: Path | None) -> Path:
    # The Pi4 deployment location is fixed.  Keep the CLI override for local
    # smoke tests, but do not infer the root from the current working folder.
    return (requested.expanduser().resolve()
            if requested is not None else PI4_BUNDLE_ROOT)


def load_generator(root: Path, impl: str = "fast") -> Any:
    sys.path.insert(0, str(root))
    if impl == "fast":
        try:
            from fast_pipeline import FastOnlineInvariantAdapter
        except ModuleNotFoundError:
            from adapters.fast_pipeline import FastOnlineInvariantAdapter
        return FastOnlineInvariantAdapter(root=root)
    try:
        try:
            from online_invariant_adapter import OnlineInvariantAdapter
        except ModuleNotFoundError:
            try:
                from adapters.online_invariant_adapter import OnlineInvariantAdapter
            except ModuleNotFoundError:
                from replay.online_invariant_adapter import OnlineInvariantAdapter
        return OnlineInvariantAdapter(root=root)
    except Exception as exc:
        raise RuntimeError(
            "could not load the online invariant adapter. Check that the "
            "full ver3.1 source, artifacts, MuJoCo XML, and dependencies are "
            "present under --repo-root."
        ) from exc


def as_scalar(value: Any) -> float:
    array = np.asarray(value)
    return float(array.reshape(-1)[0]) if array.size else float("nan")


def main() -> None:
    args = parse_args()
    if args.physics_hz <= 0 or args.monitor_hz <= 0 or args.deadline_ms < 0:
        raise ValueError("physics/monitor hz must be positive and deadline-ms non-negative")
    if args.stride < 1 or args.sleep_margin_us < 0:
        raise ValueError("stride must be >= 1 and sleep-margin-us non-negative")

    input_path = args.input.expanduser().resolve()
    output = (args.output or input_path.with_suffix(".monitor.summary.json")).resolve()
    root = locate_root(args.repo_root)

    with np.load(input_path, allow_pickle=False) as data:
        missing = [name for name in REQUIRED if name not in data.files]
        if missing:
            raise ValueError(f"NPZ is missing required monitor fields: {missing}")

        source_time = np.asarray(data["time"], dtype=np.float64)
        if source_time.ndim != 1 or source_time.size < 2:
            raise ValueError("time must contain at least two samples")
        if np.any(~np.isfinite(source_time)) or np.any(np.diff(source_time) <= 0):
            raise ValueError("time must be finite and strictly increasing")

        end = source_time.size
        if args.duration is not None:
            if args.duration <= 0:
                raise ValueError("duration must be positive")
            end = min(end, int(np.searchsorted(
                source_time - source_time[0], args.duration, side="right"
            )))
        ratio = args.physics_hz / args.monitor_hz
        monitor_stride = int(round(ratio))
        if monitor_stride < 1 or not np.isclose(ratio, monitor_stride, rtol=0, atol=1e-9):
            raise ValueError(
                "physics-hz must be an integer multiple of monitor-hz; "
                f"got {args.physics_hz:g}/{args.monitor_hz:g}"
            )
        # Keep the source at physics-hz, but call the monitor only once per
        # monitor period.  --stride is an optional additional decimation for
        # short diagnostics; it is not needed for the normal 1 kHz -> 100 Hz
        # test and is reported explicitly in the summary.
        indices = np.arange(0, end, monitor_stride * args.stride, dtype=np.int64)
        if indices.size == 0:
            raise ValueError("selected replay contains no samples")

        arrays = {
            name: np.asarray(data[name][indices])
            for name in REQUIRED[1:]
        }
        selected_time = source_time[indices]
        if "imu_updated" in data.files:
            imu_updated = np.asarray(data["imu_updated"][indices], dtype=bool)
        else:
            imu_updated = np.r_[True, np.diff(arrays["imu_timestamp"]) != 0]
        metadata = json.loads(str(data["metadata_json"].item())) if "metadata_json" in data.files else {}

    metadata["simulation_dt"] = 1.0 / args.monitor_hz * args.stride
    generator = load_generator(root, args.impl)
    generator.reset(metadata)

    relative_time = selected_time - selected_time[0]
    compute_ns = np.empty(indices.size, dtype=np.int64)
    lateness_ns = np.empty(indices.size, dtype=np.int64)
    mode_probability = np.full((indices.size, 4), np.nan, dtype=np.float64)
    mode_surprise = np.full(indices.size, np.nan, dtype=np.float64)
    p1 = np.full((indices.size, 12), np.nan, dtype=np.float64)
    p2 = np.full((indices.size, 3), np.nan, dtype=np.float64)
    p3 = np.full((indices.size, 2), np.nan, dtype=np.float64)
    p4 = np.full((indices.size, 3), np.nan, dtype=np.float64)
    p5 = np.full((indices.size, 2), np.nan, dtype=np.float64)
    p6 = np.full((indices.size, 6), np.nan, dtype=np.float64)
    stage_ns = {
        name: np.empty(indices.size, dtype=np.int64)
        for name in ("base", "p1", "p2", "p6", "total")
    }

    first_deadline_ns = time.perf_counter_ns()
    margin_ns = args.sleep_margin_us * 1000
    for row in range(indices.size):
        start_deadline_ns = first_deadline_ns + int(round(row * metadata["simulation_dt"] * 1e9))
        slot_deadline_ns = start_deadline_ns + int(round(metadata["simulation_dt"] * 1e9))
        if args.realtime:
            while True:
                now_ns = time.perf_counter_ns()
                remaining_ns = start_deadline_ns - now_ns
                if remaining_ns <= 0:
                    break
                if remaining_ns > margin_ns:
                    time.sleep((remaining_ns - margin_ns) / 1e9)

        obs = {
            "time": float(selected_time[row]),
            "txpdo.q": arrays["observed_q"][row],
            "txpdo.dq": arrays["observed_dq"][row],
            "txpdo.tau": arrays["observed_tau"][row],
            "can.gyro": arrays["observed_gyro"][row],
            "can.specific_force": arrays["observed_specific_force"][row],
            "can.quaternion": arrays["observed_quaternion"][row],
            "can.timestamp": float(arrays["imu_timestamp"][row]),
            "can.updated": bool(imu_updated[row]),
        }
        start_ns = time.perf_counter_ns()
        result = generator.step(obs)
        finish_ns = time.perf_counter_ns()
        compute_ns[row] = finish_ns - start_ns
        # Deadline lateness is measured against the end of this monitor slot,
        # not against the slot start.  Thus a 7.8 ms computation in a 10 ms
        # slot has zero lateness, while an 11 ms computation is 1 ms late.
        lateness_ns[row] = finish_ns - slot_deadline_ns
        mode_probability[row] = result["mode_probability"]
        mode_surprise[row] = as_scalar(result["mode_surprise"])
        p1[row] = result["p1"]
        p2[row] = result["p2"]
        p3[row] = result["p3"]
        p4[row] = result["p4"]
        p5[row] = result["p5"]
        p6[row] = result["p6"]
        for name in stage_ns:
            stage_ns[name][row] = result["timing_ns"][name]

    positive_lateness = np.maximum(lateness_ns, 0)
    miss_mask = lateness_ns > 0
    compute_over_deadline = compute_ns > int(round(args.deadline_ms * 1e6))
    summary = {
        "input": str(input_path),
        "root": str(root),
        "sample_count": int(indices.size),
        "source_sample_count": int(end),
        "source_duration_s": float(relative_time[-1]),
        "physics_hz": args.physics_hz,
        "monitor_hz": args.monitor_hz,
        "monitor_period_ms": float(metadata["simulation_dt"] * 1000.0),
        "realtime": bool(args.realtime),
        "stride": args.stride,
        "impl": args.impl,
        "deadline_ms": args.deadline_ms,
        "deadline_miss_count": int(np.count_nonzero(miss_mask)),
        "deadline_miss_rate": float(np.mean(miss_mask)),
        "compute_over_deadline_count": int(np.count_nonzero(compute_over_deadline)),
        "compute_over_deadline_rate": float(np.mean(compute_over_deadline)),
        "compute_ms": {
            "p50": float(np.percentile(compute_ns, 50) / 1e6),
            "p95": float(np.percentile(compute_ns, 95) / 1e6),
            "p99": float(np.percentile(compute_ns, 99) / 1e6),
            "max": float(np.max(compute_ns) / 1e6),
        },
        "stage_compute_ms": {
            name: {
                "p50": float(np.percentile(values, 50) / 1e6),
                "p95": float(np.percentile(values, 95) / 1e6),
                "max": float(np.max(values) / 1e6),
            }
            for name, values in stage_ns.items()
        },
        "lateness_ms": {
            "p50": float(np.percentile(positive_lateness, 50) / 1e6),
            "p95": float(np.percentile(positive_lateness, 95) / 1e6),
            "p99": float(np.percentile(positive_lateness, 99) / 1e6),
            "max": float(np.max(positive_lateness) / 1e6),
        },
        "online_outputs": [
            "mode_probability", "mode_surprise", "p1", "p2", "p3", "p4", "p5", "p6",
        ],
        "residual_dimension": 28,
        "ground_truth_used": False,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n")
    if args.trace:
        trace = args.trace.expanduser().resolve()
        trace.parent.mkdir(parents=True, exist_ok=True)
        with trace.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "time", "compute_ms", "lateness_ms", "mode", "mode_surprise",
                "p3_left", "p3_right", "p4_x", "p4_y", "p4_z", "p5_left", "p5_right",
            ])
            for row in range(indices.size):
                writer.writerow([
                    float(selected_time[row]), float(compute_ns[row] / 1e6),
                    float(lateness_ns[row] / 1e6), int(np.argmax(mode_probability[row])),
                    float(mode_surprise[row]), *p3[row], *p4[row], *p5[row],
                ])

    print(json.dumps(summary, indent=2))
    print(f"wrote {output}")
    if args.trace:
        print(f"wrote {args.trace}")


if __name__ == "__main__":
    main()
