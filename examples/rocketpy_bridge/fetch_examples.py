#!/usr/bin/env python3
"""Fetch and SHA-256 verify pinned RocketPy real-flight validation datasets (~1.2 MB total)."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ROCKETPY_REF_DIR = REPO_ROOT / "reference" / "rocketpy"

# Pinned upstream RocketPy commit (MIT License) for deterministic reproducibility
ROCKETPY_COMMIT_SHA = "d703905101a7019ef54cc455af28d2dcff6b5dc2"
RAW_BASE_URL = f"https://raw.githubusercontent.com/RocketPy-Team/RocketPy/{ROCKETPY_COMMIT_SHA}"

PINNED_FILES: tuple[tuple[str, str], ...] = (
    # 1. EPFL Bella Lui (2020)
    ("data/motors/aerotech/AeroTech_K828FJ.eng", "ba778b6add25bb0d866ca22b68eb63a0bac93313f4ed65afc5a720f396073d1b"),
    ("data/weather/bella_lui_weather_data_ERA5.nc", "51a60794fca3a4511436ee54821307a557576399fe5d1252bbf7c7b639809e95"),
    ("data/rockets/EPFL_Bella_Lui/bella_lui_flight_data_filtered.csv", "ccf8bcecd91d5b912e8f8b3bcf9efe13248453e1a81dc79d2b4daea4e985de2d"),
    # 2. Notre Dame NDRT (2020)
    ("data/motors/cesaroni/Cesaroni_4895L1395-P.eng", "eb09768c01f3c5f7290e77e93ee5fc307ca282c079558cf7195b5a17c7bb9784"),
    ("data/weather/ndrt_2020_weather_data_ERA5.nc", "e23b2e402bd2b8ed22cee249264601bf85d40e46391daa32dbd7b781b9979034"),
    ("data/rockets/NDRT_2020/ndrt_2020_flight_data.csv", "5e64b446199988ac183b2f3965d76da27e57496bb2a33f78df73aa23fd18d7b8"),
    # 3. PoliTo Cavour (EuRoC 2023)
    ("data/motors/cesaroni/Cesaroni_3618L995-P.eng", "efc04492a3527bdb626d8ec0c18bbbd51f02012393d3b82e00b11d167b2dad2b"),
    ("data/weather/euroc_2023_all_windows.nc", "a3d9e08eb3bb4480d1b8ef03b06878a1a1f76397fdc9dcc929fe5cc856f61d56"),
    ("data/rockets/polito/drag_coefficient_power_off.csv", "e47b9398b9e7802ac2f6edafe291edc1015fbb1ee6cb02df52404cf1b276f1c9"),
    ("data/rockets/polito/drag_coefficient_power_on.csv", "5f588e25e43b843470e1882f35e2a3be0b7f1760c6652da0c757ad203e7469ed"),
    ("data/rockets/polito/altimeter_cavour.csv", "f912724676eea0ca9ba031c3779e48f861538814170b050b7bda2887c31f29a8"),
    # 4. Tecnico Camoes (EuRoC 2023)
    ("data/rockets/camoes/thrust_source.csv", "2104527e6fc8a97d909ef7370f585618c0be6d0334fe3cc9a77e715fa865b941"),
    ("data/rockets/camoes/drag_coefficient_power_off.csv", "51842d053e3b9a372142dfd07bf5e70aeddfb0aa03989b3cd49cbfdde16394be"),
    ("data/rockets/camoes/drag_coefficient_power_on.csv", "51842d053e3b9a372142dfd07bf5e70aeddfb0aa03989b3cd49cbfdde16394be"),
    ("data/rockets/camoes/drag_airbrakes.csv", "2d5ccc7a703aedde962173ae0763f9d6b97200448bf0ce41a066ba17b03c031b"),
    ("data/rockets/camoes/actuation.csv", "b10d13b33fd3a2773e01c0e51fa8185c4616ce67abec707bfa68acd83329ac9a"),
    ("data/rockets/camoes/flight_data.csv", "8ceb1a196901569e32a6e9f09067feebb5ca1406d686e402f726e715a1be1dcc"),
    ("data/rockets/camoes/gnss_flight.csv", "ea6129167650b503477282e6dd2864530145bc33a26487a612dcfc4e781f99e6"),
    # 5. Calisto (RocketPy official Monte Carlo class example)
    ("data/motors/cesaroni/Cesaroni_M1670.eng", "a18a3ae712108760c5fdbf5c5ddaefe50bb6a429d75bc5ab4bcf7ce7716548d8"),
    ("data/rockets/calisto/powerOffDragCurve.csv", "94760a42d5f5fad4fb815f448db72201fafd2b2a3c6ec2d2c83618b2953207e0"),
    ("data/rockets/calisto/powerOnDragCurve.csv", "94760a42d5f5fad4fb815f448db72201fafd2b2a3c6ec2d2c83618b2953207e0"),
    ("data/airfoils/NACA0012-radians.txt", "dbc821ebc8191b027df640e7c1fb7b8a50dc958a7339bfde9cbcf8399e2f9be7"),
)


def fetch_rocketpy_examples(dest_root: Path = ROCKETPY_REF_DIR, force: bool = False) -> Path:
    """Download and SHA-256 verify all pinned RocketPy example files into `dest_root`."""
    dest_root.mkdir(parents=True, exist_ok=True)
    for rel_path, expected_sha256 in PINNED_FILES:
        target = dest_root / rel_path
        if target.exists() and not force:
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            if digest == expected_sha256:
                continue
        target.parent.mkdir(parents=True, exist_ok=True)
        url = f"{RAW_BASE_URL}/{rel_path}"
        with urllib.request.urlopen(url, timeout=30) as resp:
            payload = resp.read()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != expected_sha256:
            raise ValueError(f"SHA-256 mismatch for {rel_path}: expected {expected_sha256}, got {digest}")
        target.write_bytes(payload)
        print(f"[fetch-rocketpy] downloaded {rel_path} ({len(payload) / 1024:.1f} KB)")
    return dest_root


if __name__ == "__main__":
    root = fetch_rocketpy_examples()
    print(f"[fetch-rocketpy] verified {len(PINNED_FILES)} files in {root.relative_to(REPO_ROOT)}")
