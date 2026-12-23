#!/usr/bin/env python3
"""Replay an NPZ recording through the full online ver3.2 monitor.

This is the bridge between ``replay_npz.py`` and the frozen monitor code.  It
does not use PyTorch and it deliberately feeds only observed quantities to the
monitor.  Ground-truth/contact labels and injection annotations are never
passed to the adapter.

The input rate (1 kHz or 100 Hz) is detected from the recording and the monitor
runs at 100 Hz.  Each tick runs residuals P1--P6, the frozen score layer and
the frozen alarm layer, and ``compute_ms`` covers all of them.  Injection
annotations are read only after the replay, to evaluate the alarms.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapters.input_gate import monitor_indices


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
        help="pace the monitor ticks in real time (one per 10 ms)",
    )
    parser.add_argument("--physics-hz", type=float,
                        help="input rate check (default: detect from the time axis)")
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
    sys.path.insert(1, str(root))
    from adapters.online_monitor import OnlineMonitor
    return OnlineMonitor(root=root, impl=impl)


def alarm_report(time_s, relation_score, max_t, active, event, compute_ns) -> dict[str, Any]:
    events = []
    for row in np.flatnonzero(event):
        events.append({
            "time_s": round(float(time_s[row]), 6),
            "max_t": float(max_t[row]),
            "top_relation": f"P{int(np.nanargmax(relation_score[row])) + 1}",
            "relation_score": {f"P{r + 1}": (float(v) if np.isfinite(v) else None)
                               for r, v in enumerate(relation_score[row])},
            "compute_ms": float(compute_ns[row] / 1e6),
        })
    return {"event_count": len(events), "active_ticks": int(active.sum()), "events": events}


DETECTION_WINDOW_S = 30.0   # same window as the main 745-episode evaluation


def evaluate_alarms(time_s, active, event, annotations) -> dict[str, Any]:
    """Post-replay check against [t0, t0 + 30 s), also for shorter injections."""
    event_time = time_s[event]
    starts = annotations.get("anomaly_start_time", np.empty(0))
    ends = annotations.get("anomaly_end_time", np.empty(0))
    known = np.isfinite(starts)
    if "anomaly_active" not in annotations:
        return {"injection": None, "note": "recording has no injection annotation"}
    if not known.any():
        hours = len(time_s) * 0.01 / 3600.0
        return {"injection": False, "alarm_count": int(event.sum()),
                "duration_h": hours, "alarms_per_hour": float(event.sum() / hours)}
    t0, injection_end = float(starts[known][0]), float(np.nanmax(ends[known]))
    t1 = t0 + DETECTION_WINDOW_S
    inside = event_time[(event_time >= t0) & (event_time < t1)]
    before = active[time_s < t0]
    return {
        "injection": True, "start_s": t0, "end_s": injection_end,
        "detection_window_s": DETECTION_WINDOW_S,
        "observed_window_s": float(max(min(t1, time_s[-1]) - t0, 0.0)),
        "detected": bool(inside.size),
        "first_alarm_delay_s": float(inside[0] - t0) if inside.size else None,
        "alarms_before_injection": int(np.count_nonzero(event_time < t0)),
        # If an alarm is already on at t0, no new event can start and
        # "detected" says nothing about the injection.
        "alarm_already_active_at_start": bool(before.size and before[-1]),
    }


def as_scalar(value: Any) -> float:
    array = np.asarray(value)
    return float(array.reshape(-1)[0]) if array.size else float("nan")


def main() -> None:
    args = parse_args()
    if args.monitor_hz <= 0 or args.deadline_ms < 0:
        raise ValueError("monitor hz must be positive and deadline-ms non-negative")
    if args.sleep_margin_us < 0:
        raise ValueError("sleep-margin-us must be non-negative")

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
        # Same sampling grid as the frozen offline pipeline (see input_gate.py).
        indices, physics_hz, input_stride = monitor_indices(
            source_time[:end], args.monitor_hz, args.physics_hz)
        if indices.size == 0:
            raise ValueError("selected replay contains no samples")

        arrays = {
            name: np.asarray(data[name][indices])
            for name in REQUIRED[1:]
        }
        selected_time = source_time[indices]
        tx_timestamp = np.asarray(
            data["tx_timestamp" if "tx_timestamp" in data.files else "time"][indices], dtype=float)
        annotations = {name: np.asarray(data[name][:end]) for name in
                       ("anomaly_active", "anomaly_start_time", "anomaly_end_time", "fall")
                       if name in data.files}
        metadata = json.loads(str(data["metadata_json"].item())) if "metadata_json" in data.files else {}

    metadata["simulation_dt"] = 1.0 / args.monitor_hz
    generator = load_generator(root, args.impl)
    generator.reset(metadata)

    relative_time = selected_time - selected_time[0]
    compute_ns = np.empty(indices.size, dtype=np.int64)
    lateness_ns = np.empty(indices.size, dtype=np.int64)
    start_delay_ns = np.empty(indices.size, dtype=np.int64)
    cpu_ns = np.empty(indices.size, dtype=np.int64)
    gc_ns = np.zeros(indices.size, dtype=np.int64)
    gc_state = {"start": 0, "total": 0}

    def on_gc(phase, info):
        if phase == "start":
            gc_state["start"] = time.perf_counter_ns()
        else:
            gc_state["total"] += time.perf_counter_ns() - gc_state["start"]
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
        for name in ("base", "p1", "p2", "p6", "residual", "score", "alarm", "total")
    }

    relation_score = np.full((indices.size, 6), np.nan)
    max_t = np.full(indices.size, np.nan)
    alarm_active = np.zeros(indices.size, dtype=bool)
    alarm_event = np.zeros(indices.size, dtype=bool)

    gc.callbacks.append(on_gc)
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
            "txpdo.timestamp": float(tx_timestamp[row]),
        }
        gc_before = gc_state["total"]
        cpu_start = time.thread_time_ns()
        start_ns = time.perf_counter_ns()
        result = generator.step(obs)
        finish_ns = time.perf_counter_ns()
        cpu_ns[row] = time.thread_time_ns() - cpu_start
        gc_ns[row] = gc_state["total"] - gc_before
        start_delay_ns[row] = start_ns - start_deadline_ns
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
        relation_score[row] = result["relation_score"]
        max_t[row] = result["max_t"]
        alarm_active[row] = result["alarm"]["active"]
        alarm_event[row] = result["alarm"]["event"]
        for name in stage_ns:
            stage_ns[name][row] = result["timing_ns"][name]

    gc.callbacks.remove(on_gc)
    positive_lateness = np.maximum(lateness_ns, 0)
    miss_mask = lateness_ns > 0
    compute_over_deadline = compute_ns > int(round(args.deadline_ms * 1e6))
    summary = {
        "input": str(input_path),
        "root": str(root),
        "sample_count": int(indices.size),
        "source_sample_count": int(end),
        "source_duration_s": float(relative_time[-1]),
        "physics_hz": round(physics_hz, 3),
        "monitor_hz": args.monitor_hz,
        "monitor_period_ms": float(metadata["simulation_dt"] * 1000.0),
        "realtime": bool(args.realtime),
        "input_stride": input_stride,
        "impl": args.impl,
        "deadline_ms": args.deadline_ms,
        "deadline_miss_count": int(np.count_nonzero(miss_mask)),
        "deadline_miss_rate": float(np.mean(miss_mask)),
        "compute_over_deadline_count": int(np.count_nonzero(compute_over_deadline)),
        "compute_over_deadline_rate": float(np.mean(compute_over_deadline)),
        "compute_ms": {
            "mean": float(np.mean(compute_ns) / 1e6),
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
        # Wall time minus CPU time is time the process was not running, i.e.
        # the operating system gave the core to something else.
        "cpu_ms": {
            "mean": float(np.mean(cpu_ns) / 1e6),
            "p99": float(np.percentile(cpu_ns, 99) / 1e6),
            "max": float(np.max(cpu_ns) / 1e6),
        },
        "slow_ticks": {
            "wall_over_deadline": int(np.count_nonzero(compute_over_deadline)),
            "cpu_over_deadline": int(np.count_nonzero(cpu_ns > args.deadline_ms * 1e6)),
            "max_off_cpu_ms": float(np.max(compute_ns - cpu_ns) / 1e6),
            "max_gc_ms": float(np.max(gc_ns) / 1e6),
            "max_start_delay_ms": float(np.max(start_delay_ns) / 1e6),
        },
        "lateness_ms": {
            "p50": float(np.percentile(positive_lateness, 50) / 1e6),
            "p95": float(np.percentile(positive_lateness, 95) / 1e6),
            "p99": float(np.percentile(positive_lateness, 99) / 1e6),
            "max": float(np.max(positive_lateness) / 1e6),
        },
        "online_outputs": [
            "mode_probability", "mode_surprise", "p1", "p2", "p3", "p4", "p5", "p6",
            "relation_score", "max_t", "alarm",
        ],
        "residual_dimension": 28,
        "ground_truth_used": False,
        "threshold": generator.alarm.threshold,
        "alarm_rule": "max-T > threshold, 5/5 persistence, 1 s refractory",
        "alarms": alarm_report(selected_time, relation_score, max_t, alarm_active,
                               alarm_event, compute_ns),
        "evaluation": evaluate_alarms(selected_time, alarm_active, alarm_event, annotations),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(output.with_suffix(".ticks.npz"), time=selected_time, compute_ns=compute_ns,
                        cpu_ns=cpu_ns, gc_ns=gc_ns, start_delay_ns=start_delay_ns, lateness_ns=lateness_ns)
    if args.trace:
        trace = args.trace.expanduser().resolve()
        trace.parent.mkdir(parents=True, exist_ok=True)
        with trace.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "time", "compute_ms", "lateness_ms", "mode", "mode_surprise",
                *[f"p1_{i}" for i in range(12)], *[f"p2_{i}" for i in range(3)],
                "p3_left", "p3_right", "p4_x", "p4_y", "p4_z", "p5_left", "p5_right",
                *[f"p6_{i}" for i in range(6)],
                *[f"score_p{i}" for i in range(1, 7)], "max_t", "alarm_active", "alarm_event",
            ])
            for row in range(indices.size):
                writer.writerow([
                    float(selected_time[row]), float(compute_ns[row] / 1e6),
                    float(lateness_ns[row] / 1e6), int(np.argmax(mode_probability[row])),
                    float(mode_surprise[row]), *p1[row], *p2[row], *p3[row], *p4[row], *p5[row], *p6[row],
                    *relation_score[row], float(max_t[row]), int(alarm_active[row]), int(alarm_event[row]),
                ])

    print(json.dumps(summary, indent=2))
    print(f"wrote {output}")
    if args.trace:
        print(f"wrote {args.trace}")


if __name__ == "__main__":
    main()
