#!/usr/bin/env python3
"""Stream one episode through the online contact-phase filter.

  python scripts/online_contact.py data/g1/normal/test/normal_v3__test__seed4500.npz
  python scripts/online_contact.py <episode> --csv phases.csv --plot phases.png

Prints the phase sequence; if the episode carries simulator contact truth
(gt_contact), reports per-foot agreement (evaluation only; never used as input).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from monitor.contact.online import OnlineContactPhase  # noqa: E402
from monitor.contact.online_hsmm import MODE_NAMES  # noqa: E402
from monitor.io.episode import evaluation_labels, load_observations  # noqa: E402
from monitor.output import write_csv  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--plot", type=Path, help="save a phase plot (needs matplotlib)")
    parser.add_argument("--print-every", type=float, default=1.0, help="seconds between printed lines")
    args = parser.parse_args()

    stream = load_observations(args.episode)
    phase = OnlineContactPhase()
    phase.reset(stream.metadata)
    rows, contact = [], np.zeros((len(stream), 2))
    mode = np.zeros((len(stream), 4))
    next_print = 0.0
    for k in range(len(stream)):
        out = phase.step(stream.sample(k), stream.time[k], stream.imu_timestamp[k])
        mode[k], contact[k] = out["mode_probability"], out["contact_probability"]
        rows.append({"time_s": round(float(stream.time[k]), 3), "mode": out["mode"],
                     **{f"p_{n}": float(p) for n, p in zip(MODE_NAMES, out["mode_probability"])},
                     "p_left_loaded": float(out["contact_probability"][0]),
                     "p_right_loaded": float(out["contact_probability"][1])})
        if stream.time[k] >= next_print:
            print(f"t={stream.time[k]:7.2f}s  {out['mode']:<22s} "
                  f"P(L loaded)={contact[k, 0]:.2f}  P(R loaded)={contact[k, 1]:.2f}")
            next_print += args.print_every
    labels = evaluation_labels(args.episode)
    if "gt_contact" in labels:
        truth = labels["gt_contact"][: len(contact)]
        agree = ((contact > 0.5) == truth).mean(axis=0)
        print(f"agreement with simulator contact (evaluation only): "
              f"left {agree[0]:.3f}, right {agree[1]:.3f}")
    if args.csv:
        write_csv(rows, args.csv)
        print(f"-> {args.csv}")
    if args.plot:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
        ax[0].stackplot(stream.time, mode.T, labels=MODE_NAMES)
        ax[0].set_ylabel("mode posterior"); ax[0].legend(loc="upper right", fontsize=7)
        ax[1].plot(stream.time, contact[:, 0], label="P(left loaded)")
        ax[1].plot(stream.time, contact[:, 1], label="P(right loaded)")
        if "gt_contact" in labels:
            ax[1].plot(stream.time, labels["gt_contact"][: len(contact), 0] * 1.05, "k:", lw=.8,
                       label="simulator left contact")
        ax[1].set_xlabel("time (s)"); ax[1].legend(loc="upper right", fontsize=7)
        fig.tight_layout(); fig.savefig(args.plot, dpi=120)
        print(f"-> {args.plot}")


if __name__ == "__main__":
    main()
