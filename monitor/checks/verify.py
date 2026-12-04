"""Check that the frozen ver3.1 artifacts are unmodified (SHA-256)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
MANIFEST = PACKAGE / "checks" / "frozen_hashes.json"


def verify_artifacts(verbose: bool = True) -> bool:
    manifest = json.loads(MANIFEST.read_text())
    ok = True
    for relative, expected in manifest["frozen_files"].items():
        path = PACKAGE / relative
        actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "missing"
        good = actual == expected
        ok &= good
        if verbose:
            print(f"[{'ok' if good else 'MISMATCH'}] {relative}")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if verify_artifacts() else 1)
