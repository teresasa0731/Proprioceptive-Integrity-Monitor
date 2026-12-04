#!/usr/bin/env python3
"""Run the ver3.1 monitor on recorded episodes.

  python scripts/run_monitor.py data/g1/injection/closed_standard/step47c__closed__S0001__GN000__seed8000.npz
  python scripts/run_monitor.py data/g1/normal/test --out results/normal_test
  python scripts/run_monitor.py data/g1/injection/closed_standard --out results/closed --workers 4

Writes to --out:
  banks/<episode>.npz              residual bank (28 residuals + contact-mode posterior)
  scores/<episode>__scores.npz     relation scores P1-P6, max-T, alarm event indices
  events.csv, events.json          every alarm event (time, dominant relation, scores)
  summary.csv                      per episode: alarms, alarms/hour, first alarm,
                                   attack onset and detection latency (if labelled)
and prints the false-alarm rate over all episodes.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from monitor.io.episode import evaluation_labels  # noqa: E402
from monitor.output import event_rows, summary_row, write_csv, write_json, write_scores  # noqa: E402
from monitor.pipeline import ARTIFACTS, Monitor  # noqa: E402

_monitor = None


def _one(args):
    source, out, threshold, artifacts = args
    global _monitor
    if _monitor is None:
        _monitor = Monitor(artifacts=artifacts, threshold=threshold)
    result = _monitor.run(source, out)
    write_scores(result, out / "scores" / f"{source.stem}__scores.npz")
    labels = evaluation_labels(source)
    return event_rows(result), summary_row(result, labels)


def episodes(paths: list[Path]) -> list[Path]:
    found = []
    for path in paths:
        found += sorted(path.glob("*.npz")) if path.is_dir() else [path]
    return [p for p in found if not p.name.endswith("__scores.npz")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", type=Path, nargs="+", help="episode .npz files or directories")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--threshold", type=float, help="override the calibrated max-T threshold")
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS,
                        help="model directory (default: frozen ver3.1; or the output of scripts/fit.py)")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    sources = episodes(args.inputs)
    if not sources:
        raise SystemExit("no episodes found")
    jobs = [(s, args.out, args.threshold, args.artifacts) for s in sources]
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            results = list(pool.map(_one, jobs))
    else:
        results = []
        for job in jobs:
            print(f"{job[0].name}", flush=True)
            results.append(_one(job))
    events = [row for rows, _ in results for row in rows]
    summary = [row for _, row in results]
    write_csv(events, args.out / "events.csv")
    write_json(events, args.out / "events.json")
    write_csv(summary, args.out / "summary.csv")
    nominal = [r for r in summary if r["attack_onset_s"] is None]
    attacked = [r for r in summary if r["attack_onset_s"] is not None]
    if nominal:
        hours = sum(r["hours"] for r in nominal)
        alarms = sum(r["alarms"] for r in nominal)
        print(f"episodes without attack: {len(nominal)}  alarm events={alarms}  hours={hours:.3f}  "
              f"false alarms/hour={alarms / hours if hours else float('nan'):.3f}")
    if attacked:
        hit = [r for r in attacked if r["first_alarm_after_onset_s"] is not None]
        early = sum(bool(r["alarms_before_onset"]) for r in attacked)
        latency = sorted(r["latency_s"] for r in hit)
        median = latency[len(latency) // 2] if latency else float("nan")
        print(f"attacked episodes: {len(attacked)}  alarm after onset: {len(hit)}  "
              f"alarm before onset: {early}  median latency={median:.2f} s")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
