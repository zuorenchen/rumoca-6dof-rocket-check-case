#!/usr/bin/env python3
"""Fetch and SHA-256-verify the NASA HL-20 DAVE-ML aerodynamic database."""

from __future__ import annotations

import gzip
import hashlib
import shutil
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
HL20_DIR = REPO_ROOT / "reference" / "hl20"
DML_PATH = HL20_DIR / "HL20_aero.dml"
DML_URL = "https://www.daveml.org/examples/HL20_aero.dml.gz"
EXPECTED_SHA256 = "8639b55c2525fdb6c0177b8e359de5d6eb984a3b4b35b4d1e5898d54ddc1f44e"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_hl20_dml(force: bool = False) -> Path:
    """Return path to verified `reference/hl20/HL20_aero.dml`, downloading if absent."""
    HL20_DIR.mkdir(parents=True, exist_ok=True)
    if DML_PATH.exists() and not force:
        digest = _sha256(DML_PATH)
        if digest == EXPECTED_SHA256:
            return DML_PATH
        print(f"[fetch_hl20] SHA-256 mismatch on existing {DML_PATH}: {digest}; re-fetching")

    gz_path = HL20_DIR / "HL20_aero.dml.gz"
    req = urllib.request.Request(DML_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, gz_path.open("wb") as out:
        shutil.copyfileobj(resp, out)

    with gzip.open(gz_path, "rb") as src, DML_PATH.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    gz_path.unlink(missing_ok=True)

    digest = _sha256(DML_PATH)
    if digest != EXPECTED_SHA256:
        raise RuntimeError(
            f"HL20_aero.dml SHA-256 mismatch: expected {EXPECTED_SHA256}, got {digest}"
        )
    print(f"[fetch_hl20] Verified {DML_PATH.relative_to(REPO_ROOT)} ({DML_PATH.stat().st_size} bytes)")
    return DML_PATH


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-download even if cached")
    args = parser.parse_args()
    ensure_hl20_dml(force=args.force)
