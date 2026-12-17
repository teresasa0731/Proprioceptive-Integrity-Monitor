#!/usr/bin/env python3
"""Compare the reference and fast P1--P6 adapters tick by tick.

Usage (bundle root on the Pi4, or repo root with --repo-root):
    python3 verify_fast_pipeline.py data/log/demo_obstacle_clean.npz [--repo-root .] [--duration 20]

Reports the max absolute difference of mode probability, surprise and all 28
residual components (NaN patterns must match), and per-tick compute of both.
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("--repo-root", type=Path, default=HERE)
    ap.add_argument("--monitor-hz", type=float, default=100.0)
    ap.add_argument("--physics-hz", type=float, default=1000.0)
    ap.add_argument("--duration", type=float)
    ap.add_argument("--tol", type=float, default=1e-9)
    a = ap.parse_args()
    root = a.repo_root.expanduser().resolve()
    sys.path.insert(0, str(root)); sys.path.insert(0, str(HERE))
    try:
        from online_invariant_adapter import OnlineInvariantAdapter
        from fast_pipeline import FastOnlineInvariantAdapter
    except ModuleNotFoundError:
        from adapters.online_invariant_adapter import OnlineInvariantAdapter
        from adapters.fast_pipeline import FastOnlineInvariantAdapter

    d = dict(np.load(a.input, allow_pickle=False))
    t = np.asarray(d["time"], float)
    end = t.size if a.duration is None else int(np.searchsorted(t - t[0], a.duration, side="right"))
    idx = np.arange(0, end, int(round(a.physics_hz / a.monitor_hz)))
    md = json.loads(str(d["metadata_json"].item())) if "metadata_json" in d else {}
    md["simulation_dt"] = 1.0 / a.monitor_hz
    ts = np.asarray(d["imu_timestamp"])[idx]
    upd = np.asarray(d["imu_updated"])[idx].astype(bool) if "imu_updated" in d else np.r_[True, np.diff(ts) != 0]

    ref = OnlineInvariantAdapter(root=root); ref.reset(dict(md))
    fast = FastOnlineInvariantAdapter(root=root); fast.reset(dict(md))
    keys = ("mode_probability", "mode_surprise", "residual")
    worst = {k: 0.0 for k in keys}; nan_mismatch = 0
    t_ref = []; t_fast = []
    for row, i in enumerate(idx):
        obs = {"time": float(t[i]), "txpdo.q": d["observed_q"][i], "txpdo.dq": d["observed_dq"][i],
               "txpdo.tau": d["observed_tau"][i], "can.gyro": d["observed_gyro"][i],
               "can.specific_force": d["observed_specific_force"][i],
               "can.quaternion": d["observed_quaternion"][i],
               "can.timestamp": float(ts[row]), "can.updated": bool(upd[row])}
        s = time.perf_counter_ns(); r = ref.step(obs); t_ref.append(time.perf_counter_ns() - s)
        s = time.perf_counter_ns(); f = fast.step(obs); t_fast.append(time.perf_counter_ns() - s)
        for k in keys:
            x = np.atleast_1d(np.asarray(r[k], float)); y = np.atleast_1d(np.asarray(f[k], float))
            nx, ny = np.isnan(x), np.isnan(y)
            nan_mismatch += int(np.count_nonzero(nx != ny))
            ok = ~nx & ~ny
            if ok.any():
                worst[k] = max(worst[k], float(np.max(np.abs(x[ok] - y[ok]))))
    t_ref = np.asarray(t_ref) / 1e6; t_fast = np.asarray(t_fast) / 1e6
    report = {
        "ticks": int(idx.size),
        "max_abs_diff": worst,
        "nan_pattern_mismatch": nan_mismatch,
        "reference_ms": {"p50": float(np.median(t_ref)), "p95": float(np.percentile(t_ref, 95)), "max": float(t_ref.max())},
        "fast_ms": {"p50": float(np.median(t_fast)), "p95": float(np.percentile(t_fast, 95)), "max": float(t_fast.max())},
    }
    report["speedup_p50"] = report["reference_ms"]["p50"] / report["fast_ms"]["p50"]
    passed = nan_mismatch == 0 and all(v <= a.tol for v in worst.values())
    report["pass"] = bool(passed)
    print(json.dumps(report, indent=2))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
