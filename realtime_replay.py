#!/usr/bin/env python3
"""Replay a logged NPZ stream at 1 kHz with an optional 400 Hz IMU stream.

This is intentionally independent of PyTorch and MuJoCo.  It replays the
already-recorded sensor/control packets and measures whether a Raspberry Pi
can consume them on schedule.  It does not rerun the policy or apply an
injection JSON; an injected NPZ is already the result of that injection.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np


def percentile(values_ns: np.ndarray, q: float) -> float | None:
    if values_ns.size == 0:
        return None
    return float(np.percentile(values_ns, q) / 1e6)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="source .npz recording")
    parser.add_argument(
        "--output", type=Path,
        help="JSON summary path (default: <input>.replay.summary.json)",
    )
    parser.add_argument(
        "--realtime", action="store_true",
        help="pace replay against monotonic wall clock",
    )
    parser.add_argument("--physics-hz", type=float, default=1000.0)
    parser.add_argument("--imu-hz", type=float, default=400.0)
    parser.add_argument(
        "--duration", type=float,
        help="replay only the first N seconds of the recording",
    )
    parser.add_argument(
        "--deadline-ms", type=float, default=0.1,
        help="positive lateness counted as a deadline miss (default: 0.1 ms)",
    )
    parser.add_argument(
        "--sleep-margin-us", type=int, default=100,
        help="wake-up margin before each deadline (default: 100 us)",
    )
    return parser.parse_args()


def validate_recording(data: np.lib.npyio.NpzFile, physics_hz: float) -> tuple[np.ndarray, int]:
    if "time" not in data:
        raise ValueError("NPZ is missing required array: time")
    source_time = np.asarray(data["time"], dtype=np.float64)
    if source_time.ndim != 1 or source_time.size < 2:
        raise ValueError("time must be a one-dimensional array with >=2 samples")
    dt = np.diff(source_time)
    if np.any(~np.isfinite(source_time)) or np.any(dt <= 0):
        raise ValueError("time must be finite and strictly increasing")
    expected_dt = 1.0 / physics_hz
    median_dt = float(np.median(dt))
    if not math.isclose(median_dt, expected_dt, rel_tol=0.02, abs_tol=1e-6):
        raise ValueError(
            f"recording median dt={median_dt:.9f}s does not match "
            f"physics_hz={physics_hz:g}"
        )
    return source_time, source_time.size


def main() -> None:
    args = parse_args()
    if args.physics_hz <= 0 or args.imu_hz <= 0:
        raise ValueError("physics-hz and imu-hz must be positive")
    if args.imu_hz > args.physics_hz:
        raise ValueError("imu-hz cannot exceed physics-hz")
    if args.deadline_ms < 0 or args.sleep_margin_us < 0:
        raise ValueError("deadline-ms and sleep-margin-us cannot be negative")

    output = args.output or args.input.with_suffix(".replay.summary.json")
    with np.load(args.input, allow_pickle=False) as data:
        source_time, sample_count = validate_recording(data, args.physics_hz)
        first_time = float(source_time[0])
        relative_time = source_time - first_time
        if args.duration is not None:
            if args.duration <= 0:
                raise ValueError("duration must be positive")
            sample_count = min(
                sample_count,
                int(np.searchsorted(relative_time, args.duration, side="right")),
            )
            if sample_count < 1:
                raise ValueError("duration selects no samples")

        arrays: dict[str, np.ndarray] = {}
        if "imu_updated" in data:
            imu_mask = np.asarray(data["imu_updated"][:sample_count], dtype=bool)
        else:
            # Fallback for older logs: rational accumulator for 400/1000 Hz.
            imu_mask = np.zeros(sample_count, dtype=bool)
            accumulator = 0.0
            for index in range(sample_count):
                accumulator += args.imu_hz
                if accumulator >= args.physics_hz:
                    accumulator -= args.physics_hz
                    imu_mask[index] = True

        # Touch the principal arrays once before timing to avoid measuring
        # first-access page faults as part of the steady-state loop.
        fields = [
            name for name in (
                "observed_q", "observed_dq", "observed_tau",
                "observed_gyro", "observed_specific_force",
                "observed_quaternion", "target_position_post",
                "anomaly_active", "anomaly_channel", "anomaly_type",
            ) if name in data
        ]
        # NPZ is a compressed archive.  Indexing data[name] inside the timing
        # loop would decompress the member repeatedly and completely distort
        # the realtime benchmark, so materialize each stream once here.
        for name in fields:
            arrays[name] = np.asarray(data[name][:sample_count])

        actual_ns = np.empty(sample_count, dtype=np.int64)
        scheduled_ns = np.empty(sample_count, dtype=np.int64)
        imu_count = 0
        wall_start_ns = time.perf_counter_ns()
        first_deadline_ns = wall_start_ns
        margin_ns = args.sleep_margin_us * 1000

        for index in range(sample_count):
            deadline_ns = first_deadline_ns + int(round(relative_time[index] * 1e9))
            if args.realtime:
                while True:
                    now_ns = time.perf_counter_ns()
                    remaining_ns = deadline_ns - now_ns
                    if remaining_ns <= 0:
                        break
                    if remaining_ns > margin_ns:
                        time.sleep((remaining_ns - margin_ns) / 1e9)
                    else:
                        # Short busy wait gives better 1 kHz timing than a
                        # final sleep on Linux while keeping most CPU idle.
                        pass

            # This is the consumer boundary.  Accessing the arrays represents
            # handing the packet to the realtime monitor/logger.
            for name in fields:
                value = arrays[name][index]
                if np.asarray(value).size:
                    _ = value.flat[0]
            if imu_mask[index]:
                imu_count += 1
                for name in ("observed_gyro", "observed_specific_force", "observed_quaternion"):
                    if name in arrays:
                        _ = arrays[name][index].flat[0]

            actual_ns[index] = time.perf_counter_ns()
            scheduled_ns[index] = deadline_ns

        elapsed_ns = actual_ns - wall_start_ns
        lateness_ns = actual_ns - scheduled_ns
        positive_lateness_ns = np.maximum(lateness_ns, 0)
        miss_limit_ns = int(round(args.deadline_ms * 1e6))
        miss_mask = lateness_ns > miss_limit_ns
        replay_duration_s = float(relative_time[sample_count - 1])
        wall_duration_s = float((actual_ns[-1] - wall_start_ns) / 1e9)

        summary = {
            "input": str(args.input),
            "sample_count": int(sample_count),
            "source_duration_s": replay_duration_s,
            "physics_hz": args.physics_hz,
            "imu_hz_requested": args.imu_hz,
            "imu_samples": int(imu_count),
            "realtime": bool(args.realtime),
            "wall_duration_s": wall_duration_s,
            "speed_ratio": (replay_duration_s / wall_duration_s
                             if wall_duration_s > 0 else None),
            "deadline_ms": args.deadline_ms,
            "deadline_miss_count": int(np.count_nonzero(miss_mask)),
            "deadline_miss_rate": float(np.mean(miss_mask)),
            "lateness_ms": {
                "p50": percentile(positive_lateness_ns, 50),
                "p95": percentile(positive_lateness_ns, 95),
                "p99": percentile(positive_lateness_ns, 99),
                "max": float(np.max(positive_lateness_ns) / 1e6),
            },
            "mean_loop_ms": float(np.mean(np.diff(actual_ns)) / 1e6)
            if sample_count > 1 else None,
            "fields_touched": fields,
        }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
