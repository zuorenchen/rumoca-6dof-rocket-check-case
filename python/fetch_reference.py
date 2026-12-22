#!/usr/bin/env python3
"""Fetch and extract NASA NESC 2015 6-DoF check-case models and reference CSVs."""

from __future__ import annotations

import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REF_DIR = REPO_ROOT / "reference"
_CACHE_ENV = os.environ.get("NESC_CACHE_DIR")
CACHE_DIR = Path(_CACHE_ENV) if _CACHE_ENV else None

BASE_URL = "https://nescacademy.nasa.gov/src/flightsim"

ARCHIVES = [
    ("Models/Atmospheric_models.zip", "Atmospheric_models.zip", "models"),
    ("Datasets/Atmos_01_DroppedSphere.zip", "Atmos_01_DroppedSphere.zip", "data/Atmos_01"),
    ("Datasets/Atmos_02_TumblingBrickNoDamping.zip", "Atmos_02_TumblingBrickNoDamping.zip", "data/Atmos_02"),
    ("Datasets/Atmos_06_DroppedSphereEllipsoidalNoWind.zip", "Atmos_06_DroppedSphereEllipsoidalNoWind.zip", "data/Atmos_06"),
    ("Datasets/Atmos_09_EastwardCannonball.zip", "Atmos_09_EastwardCannonball.zip", "data/Atmos_09"),
    ("Datasets/Atmos_17_TwoStageRocketToOrbit.zip", "Atmos_17_TwoStageRocketToOrbit.zip", "data/Atmos_17"),
]


def _ensure_zip(remote_rel: str, filename: str, zdir: Path) -> Path:
    dest = zdir / filename
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    if CACHE_DIR is not None:
        cached = CACHE_DIR / filename
        if cached.exists() and cached.stat().st_size > 0:
            print(f"[cache] {filename}")
            shutil.copy2(cached, dest)
            return dest
    url = f"{BASE_URL}/{remote_rel}"
    print(f"[download] {url}")
    urllib.request.urlretrieve(url, dest)
    return dest


def _extract_clean(zip_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            name = member.filename
            if "__MACOSX" in name or Path(name).name.startswith("._"):
                continue
            zf.extract(member, out_dir)


def main() -> None:
    zdir = REF_DIR / "zips"
    zdir.mkdir(parents=True, exist_ok=True)

    for remote_rel, filename, target_sub in ARCHIVES:
        zp = _ensure_zip(remote_rel, filename, zdir)
        out_dir = REF_DIR / target_sub
        _extract_clean(zp, out_dir)

    # Extract nested two-stage_package.zip
    inner = REF_DIR / "models" / "two-stage_package.zip"
    if inner.exists():
        _extract_clean(inner, REF_DIR / "models" / "two-stage")

    # Summary verification
    dmls = sorted(p.relative_to(REF_DIR) for p in (REF_DIR / "models").rglob("*.dml"))
    csvs = sorted(p.relative_to(REF_DIR) for p in (REF_DIR / "data").rglob("*.csv"))
    print(f"Extracted {len(dmls)} .dml model files:")
    for p in dmls:
        if "f16" not in str(p).lower():
            print(f"  - {p}")
    print(f"Extracted {len(csvs)} reference CSV files:")
    for p in csvs:
        print(f"  - {p}")
    assert len(csvs) >= 10, f"Expected >= 10 CSV files, got {len(csvs)}"
    assert any("twostage_aero.dml" in str(p) for p in dmls)
    assert any("twostage_prop.dml" in str(p) for p in dmls)
    assert any("twostage_inertia.dml" in str(p) for p in dmls)
    print("Reference data ready.")


if __name__ == "__main__":
    main()
