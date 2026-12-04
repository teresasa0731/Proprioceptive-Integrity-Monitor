#!/usr/bin/env python3
"""Refit ver3.1 from your own normal data (Normal-Train / Normal-Calibration only).

  python scripts/fit.py --train data/g1/normal/train --calibration data/g1/normal/calibration --out my_artifacts
  python scripts/fit.py ... --refit-contact      # also refit the contact HSMM (offline)

Steps:
  [contact, optional] features + torque pseudo-labels on Train -> HSMM fit
  residual banks for Train and Calibration (using the contact model in --out, or the frozen one)
  physical + soft + tail models on Train; threshold on Calibration (<= 3 events/hour)

Use the result with:  python scripts/run_monitor.py ... --artifacts my_artifacts
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from monitor.contact.offline import build_feature_cache, fit_contact_model, save_contact_model  # noqa: E402
from monitor.io.episode import source_stride  # noqa: E402
from monitor.residuals.bank import CONTACT_MODEL, residual_bank  # noqa: E402
from monitor.statistics import fit as stats  # noqa: E402


def banks(sources: list[Path], out: Path, contact_model: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    built = []
    for source in sources:
        target = out / source.name
        if not target.exists():
            print(f"bank {source.name}", flush=True)
            residual_bank(source, target, stride=source_stride(source), contact_model=contact_model)
        built.append(target)
    return built


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--refit-contact", action="store_true")
    parser.add_argument("--budget", type=float, default=3.0, help="alarm events per hour")
    args = parser.parse_args()

    train = sorted(args.train.glob("*.npz"))
    calibration = sorted(args.calibration.glob("*.npz"))
    args.out.mkdir(parents=True, exist_ok=True)
    contact = args.out / "contact_model.npz"
    if args.refit_contact:
        cache = build_feature_cache(train, args.out / "work" / "contact_features")
        save_contact_model(fit_contact_model(cache), contact)
        print(f"contact model -> {contact}")
    else:
        shutil.copy(CONTACT_MODEL, contact)
    train_banks = banks(train, args.out / "work" / "banks" / "train", contact)
    calibration_banks = banks(calibration, args.out / "work" / "banks" / "calibration", contact)
    models = stats.fit_models(train_banks)
    threshold = stats.calibrate(models, calibration_banks, args.budget)
    stats.save(models, threshold, args.out)
    shutil.copy(stats.P5_PRECISION, args.out / stats.P5_PRECISION.name)
    print(f"threshold={threshold['threshold']:.6f}  calibration events={threshold['events']}  "
          f"hours={threshold['hours']:.3f}  -> {args.out}")


if __name__ == "__main__":
    main()
