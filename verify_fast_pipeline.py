#!/usr/bin/env python3
"""Compare the online monitor with the reference and frozen offline paths.

Usage (bundle root on the Pi4, or repo root with --repo-root):
    python3 verify_fast_pipeline.py data/log/demo_obstacle_clean.npz [--repo-root .] [--duration 20]

Reports the max absolute difference of mode probability, surprise and all 28
residual components (NaN patterns must match), and per-tick compute of both.

It then runs the whole frozen offline chain on the same file, starting from the
raw recording (``residual_bank`` -> ``score_episode`` -> ``alarm_events``), and
compares every residual, validity flag, relation score, max-T and alarm time.
The offline chain picks its own samples and IMU updates, so input errors are
caught too.  It needs SciPy; ``--no-frozen`` skips it.
"""
from __future__ import annotations

import argparse, json, sys, tempfile, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("--repo-root", type=Path, default=HERE)
    ap.add_argument("--monitor-hz", type=float, default=100.0)
    ap.add_argument("--duration", type=float)
    ap.add_argument("--tol", type=float, default=1e-9)
    ap.add_argument("--no-frozen", action="store_true",
                    help="skip the comparison against the frozen offline chain (no SciPy needed)")
    a = ap.parse_args()
    root = a.repo_root.expanduser().resolve()
    sys.path.insert(0, str(root)); sys.path.insert(0, str(HERE))
    from adapters.input_gate import ImuUpdateGate, monitor_indices
    from adapters.online_invariant_adapter import OnlineInvariantAdapter
    from adapters.online_monitor import OnlineMonitor

    d = dict(np.load(a.input, allow_pickle=False))
    t = np.asarray(d["time"], float)
    end = t.size if a.duration is None else int(np.searchsorted(t - t[0], a.duration, side="right"))
    idx, _, stride = monitor_indices(t[:end], a.monitor_hz)
    md = json.loads(str(d["metadata_json"].item())) if "metadata_json" in d else {}
    md["simulation_dt"] = 1.0 / a.monitor_hz
    tx = np.asarray(d.get("tx_timestamp", d["time"]), float)

    ref = OnlineInvariantAdapter(root=root); ref.reset(dict(md)); gate = ImuUpdateGate()
    monitor = OnlineMonitor(root=root); monitor.reset(dict(md))
    keys = ("mode_probability", "mode_surprise", "residual")
    worst = {k: 0.0 for k in keys}; nan_mismatch = 0
    t_ref = []; t_fast = []
    on = {k: [] for k in ("mode_probability", "residual", "valid", "relation_score", "max_t", "event")}

    def difference(x, y):
        x = np.atleast_1d(np.asarray(x, float)); y = np.atleast_1d(np.asarray(y, float))
        nx, ny = np.isnan(x), np.isnan(y); ok = ~nx & ~ny
        return (float(np.max(np.abs(x[ok] - y[ok]))) if ok.any() else 0.0,
                int(np.count_nonzero(nx != ny)))

    for i in idx:
        obs = {"time": float(t[i]), "txpdo.q": d["observed_q"][i], "txpdo.dq": d["observed_dq"][i],
               "txpdo.tau": d["observed_tau"][i], "txpdo.timestamp": float(tx[i]),
               "can.gyro": d["observed_gyro"][i],
               "can.specific_force": d["observed_specific_force"][i],
               "can.quaternion": d["observed_quaternion"][i],
               "can.timestamp": float(d["imu_timestamp"][i])}
        s = time.perf_counter_ns(); r = ref.step(gate.apply(obs)); t_ref.append(time.perf_counter_ns() - s)
        f = monitor.step(obs); t_fast.append(f["timing_ns"]["residual"])
        for k in keys:
            value, nans = difference(r[k], f[k])
            worst[k] = max(worst[k], value); nan_mismatch += nans
        for k in on:
            on[k].append(np.array(f["alarm"]["event"] if k == "event" else f[k]))
    on = {k: np.asarray(v) for k, v in on.items()}

    frozen = None
    if not a.no_frozen:
        from ours.ours_ver3_2.decision.alarm import alarm_events
        from ours.ours_ver3_2.pipeline.build_residuals import residual_bank
        from ours.ours_ver3_2.scoring.fusion import score_episode
        from adapters.online_scorer import load_artifacts
        with tempfile.TemporaryDirectory() as tmp:
            raw = a.input
            if end != t.size:
                raw = Path(tmp) / "cut.npz"
                np.savez(raw, **{k: v[:end] if v.ndim and len(v) == t.size else v for k, v in d.items()})
            residual_bank(raw, Path(tmp) / "bank.npz", stride=stride)
            with np.load(Path(tmp) / "bank.npz", allow_pickle=False) as z:
                bank = {k: np.asarray(z[k]) for k in z.files}
        art = load_artifacts(root)
        relation, max_t, _, _ = score_episode(bank, art["physical"], art["soft"], art["tail"])
        frozen = {}; fnan = 0
        for name, x, y in (("mode_probability", bank["mode_probability"], on["mode_probability"]),
                           ("residual", bank["scores"], on["residual"]),
                           ("relation_score", relation, on["relation_score"]),
                           ("max_t", max_t, on["max_t"])):
            frozen[name], nans = difference(x, y); fnan += nans
        valid_mismatch = int(np.count_nonzero(bank["valid"] != on["valid"]))
        expected = bank["time"][alarm_events(max_t, bank["time"], monitor.alarm.threshold)].tolist()
        got = t[idx][on["event"]].tolist()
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
    if frozen is not None:
        report["frozen_reference"] = "residual_bank -> score_episode -> alarm_events"
        report["frozen_max_abs_diff"] = frozen
        report["frozen_nan_pattern_mismatch"] = fnan
        report["frozen_valid_mismatch"] = valid_mismatch
        report["alarm_times_frozen"] = expected
        report["alarm_times_online"] = got
        passed = (passed and fnan == 0 and valid_mismatch == 0 and got == expected
                  and all(v <= a.tol for v in frozen.values()))
    report["pass"] = bool(passed)
    print(json.dumps(report, indent=2))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
