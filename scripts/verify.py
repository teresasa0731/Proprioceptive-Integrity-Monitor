#!/usr/bin/env python3
"""Check this copy of ver3.1.

  python scripts/verify.py                               # frozen artifact SHA-256
  python scripts/verify.py --normal-train data/g1/normal/train
      also rebuilds the residual banks of seeds 4200-4202 and compares P6 with the
      registered reference hashes (P1-P5 with --reference-banks DIR)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from monitor.checks.verify import MANIFEST, verify_artifacts  # noqa: E402
from monitor.io.episode import source_stride  # noqa: E402
from monitor.residuals.bank import residual_bank  # noqa: E402


def digest(array) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--normal-train", type=Path)
    parser.add_argument("--reference-banks", type=Path)
    args = parser.parse_args()
    ok = verify_artifacts()
    if args.normal_train:
        manifest = json.loads(MANIFEST.read_text())
        for seed in manifest["equivalence_seeds"]:
            source = args.normal_train / f"normal_v3__train__seed{seed}.npz"
            with tempfile.TemporaryDirectory() as tmp:
                built = Path(tmp) / source.name
                residual_bank(source, built, stride=source_stride(source))
                with np.load(built) as bank:
                    expected = manifest["p6_reference_hashes"][str(seed)]
                    good = (digest(bank["scores"][:, 22:]) == expected["values"]
                            and digest(bank["valid"][:, 22:]) == expected["valid"])
                    if args.reference_banks:
                        with np.load(args.reference_banks / source.name) as ref:
                            good &= np.allclose(bank["scores"][:, :22], ref["scores"][:, :22],
                                                rtol=0, atol=1e-12, equal_nan=True)
            ok &= good
            print(f"[{'ok' if good else 'MISMATCH'}] residual bank seed {seed}")
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
