#!/usr/bin/env python3
"""Fetch and extract NASA NESC 2015 6-DoF check-case models and reference CSVs."""

from __future__ import annotations

import os
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REF_DIR = REPO_ROOT / "reference"
_CACHE_ENV = os.environ.get("NESC_CACHE_DIR")
CACHE_DIR = Path(_CACHE_ENV) if _CACHE_ENV else None

BASE_URL = "https://nescacademy.nasa.gov/src/flightsim"
USER_AGENT = "rumoca-6dof-rocket-check-case/1.0"

ARCHIVES = [
    ("Models/Atmospheric_models.zip", "Atmospheric_models.zip", "models", "*.dml"),
    ("Datasets/Atmos_01_DroppedSphere.zip", "Atmos_01_DroppedSphere.zip", "data/Atmos_01", "*.csv"),
    ("Datasets/Atmos_02_TumblingBrickNoDamping.zip", "Atmos_02_TumblingBrickNoDamping.zip", "data/Atmos_02", "*.csv"),
    ("Datasets/Atmos_03_TumblingBrickDamping.zip", "Atmos_03_TumblingBrickDamping.zip", "data/Atmos_03", "*.csv"),
    ("Datasets/Atmos_04_DroppedSphereRoundNonRotation.zip", "Atmos_04_DroppedSphereRoundNonRotation.zip", "data/Atmos_04", "*.csv"),
    ("Datasets/Atmos_05_DroppedSphereRoundRotation.zip", "Atmos_05_DroppedSphereRoundRotation.zip", "data/Atmos_05", "*.csv"),
    ("Datasets/Atmos_06_DroppedSphereEllipsoidalNoWind.zip", "Atmos_06_DroppedSphereEllipsoidalNoWind.zip", "data/Atmos_06", "*.csv"),
    ("Datasets/Atmos_07_DroppedSphereSteadyWind.zip", "Atmos_07_DroppedSphereSteadyWind.zip", "data/Atmos_07", "*.csv"),
    ("Datasets/Atmos_08_DroppedSphere2DWindShear.zip", "Atmos_08_DroppedSphere2DWindShear.zip", "data/Atmos_08", "*.csv"),
    ("Datasets/Atmos_09_EastwardCannonball.zip", "Atmos_09_EastwardCannonball.zip", "data/Atmos_09", "*.csv"),
    ("Datasets/Atmos_10_NorthwardCannonball.zip", "Atmos_10_NorthwardCannonball.zip", "data/Atmos_10", "*.csv"),
    ("Datasets/Atmos_17_TwoStageRocketToOrbit.zip", "Atmos_17_TwoStageRocketToOrbit.zip", "data/Atmos_17", "*.csv"),
    ("Models/Orbital_models.zip", "Orbital_models.zip", "models/orbital", "*"),
    ("Datasets/Orbit_02_Propagation.zip", "Orbit_02_Propagation.zip", "data/Orbit_02", "*.csv"),
    ("Datasets/Orbit_03A_Gravity.zip", "Orbit_03A_Gravity.zip", "data/Orbit_03A", "*.csv"),
    ("Datasets/Orbit_03B_Gravity.zip", "Orbit_03B_Gravity.zip", "data/Orbit_03B", "*.csv"),
    ("Datasets/Orbit_04_PlanetaryEphemeris.zip", "Orbit_04_PlanetaryEphemeris.zip", "data/Orbit_04", "*.csv"),
    ("Datasets/Orbit_05A_AtmosModeling.zip", "Orbit_05A_AtmosModeling.zip", "data/Orbit_05A", "*.csv"),
    ("Datasets/Orbit_05B_AtmosModeling.zip", "Orbit_05B_AtmosModeling.zip", "data/Orbit_05B", "*.csv"),
    ("Datasets/Orbit_05C_AtmosModeling.zip", "Orbit_05C_AtmosModeling.zip", "data/Orbit_05C", "*.csv"),
    ("Datasets/Orbit_06A_ExtForceEffects.zip", "Orbit_06A_ExtForceEffects.zip", "data/Orbit_06A", "*.csv"),
    ("Datasets/Orbit_06B_ExtForceEffects.zip", "Orbit_06B_ExtForceEffects.zip", "data/Orbit_06B", "*.csv"),
    ("Datasets/Orbit_06C_ExtForceEffects.zip", "Orbit_06C_ExtForceEffects.zip", "data/Orbit_06C", "*.csv"),
    ("Datasets/Orbit_06D_ExtForceEffects.zip", "Orbit_06D_ExtForceEffects.zip", "data/Orbit_06D", "*.csv"),
    ("Datasets/Orbit_07A_CombTranslational.zip", "Orbit_07A_CombTranslational.zip", "data/Orbit_07A", "*.csv"),
    ("Datasets/Orbit_07B_CombTranslational.zip", "Orbit_07B_CombTranslational.zip", "data/Orbit_07B", "*.csv"),
    ("Datasets/Orbit_07C_CombTranslational.zip", "Orbit_07C_CombTranslational.zip", "data/Orbit_07C", "*.csv"),
    ("Datasets/Orbit_07D_CombTranslational.zip", "Orbit_07D_CombTranslational.zip", "data/Orbit_07D", "*.csv"),
    ("Datasets/Orbit_08A_TorqueFreeRotation.zip", "Orbit_08A_TorqueFreeRotation.zip", "data/Orbit_08A", "*.csv"),
    ("Datasets/Orbit_08B_TorqueFreeRotation.zip", "Orbit_08B_TorqueFreeRotation.zip", "data/Orbit_08B", "*.csv"),
    ("Datasets/Orbit_09A_TorqueDrivenRotation.zip", "Orbit_09A_TorqueDrivenRotation.zip", "data/Orbit_09A", "*.csv"),
    ("Datasets/Orbit_09B_TorqueDrivenRotation.zip", "Orbit_09B_TorqueDrivenRotation.zip", "data/Orbit_09B", "*.csv"),
    ("Datasets/Orbit_09C_TorqueDrivenRotation.zip", "Orbit_09C_TorqueDrivenRotation.zip", "data/Orbit_09C", "*.csv"),
    ("Datasets/Orbit_09D_TorqueDrivenRotation.zip", "Orbit_09D_TorqueDrivenRotation.zip", "data/Orbit_09D", "*.csv"),
    ("Datasets/Orbit_10A_GravGradient.zip", "Orbit_10A_GravGradient.zip", "data/Orbit_10A", "*.csv"),
    ("Datasets/Orbit_10B_GravGradient.zip", "Orbit_10B_GravGradient.zip", "data/Orbit_10B", "*.csv"),
    ("Datasets/Orbit_10C_GravGradient.zip", "Orbit_10C_GravGradient.zip", "data/Orbit_10C", "*.csv"),
    ("Datasets/Orbit_10D_GravGradient.zip", "Orbit_10D_GravGradient.zip", "data/Orbit_10D", "*.csv"),
    ("Datasets/Orbit_11_Integrated6DOF.zip", "Orbit_11_Integrated6DOF.zip", "data/Orbit_11", "*.csv"),
]


def _download_with_retry(url: str, dest: Path, max_attempts: int = 3, timeout_s: int = 60) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, max_attempts + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp, tmp.open("wb") as fp:
                shutil.copyfileobj(resp, fp)
            tmp.replace(dest)
            return
        except Exception as exc:
            if tmp.exists():
                tmp.unlink()
            if attempt == max_attempts:
                raise
            delay = 2 ** attempt
            print(f"[retry {attempt}/{max_attempts}] {url} failed ({exc}); sleeping {delay}s")
            time.sleep(delay)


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
    _download_with_retry(url, dest)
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

    for remote_rel, filename, target_sub, sentinel_glob in ARCHIVES:
        out_dir = REF_DIR / target_sub
        if out_dir.exists() and any(out_dir.rglob(sentinel_glob)):
            continue
        zp = _ensure_zip(remote_rel, filename, zdir)
        _extract_clean(zp, out_dir)

    # Extract nested two-stage_package.zip
    inner = REF_DIR / "models" / "two-stage_package.zip"
    inner_out = REF_DIR / "models" / "two-stage"
    if inner.exists() and not (inner_out.exists() and any(inner_out.rglob("twostage_*.dml"))):
        _extract_clean(inner, inner_out)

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
