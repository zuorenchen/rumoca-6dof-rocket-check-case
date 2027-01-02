#!/usr/bin/env python3
"""Fetch NASA NESC 2023 Lunar check-case `sim_07` reference CSVs for all 17 scenarios."""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.py.case_config import load_all_case_configs

BASE_URL = "https://nescacademy.nasa.gov/workshop/FlightSim/2023"
DATA_ROOT = REPO_ROOT / "reference" / "lunar" / "data"
USER_AGENT = "rumoca-6dof-rocket-check-case/1.0"


def fetch_lunar_reference(sim: str = "sim_07") -> None:
    configs = load_all_case_configs(categories=("lunar",))
    n_dl = 0
    n_cached = 0
    for cfg in sorted(configs.values(), key=lambda c: c.case_id):
        scn = str(cfg.meta_extra["scn_dir"])
        prefix = str(cfg.meta_extra["file_prefix"])
        dst = DATA_ROOT / scn / f"{prefix}_{sim}.csv"
        if dst.exists() and dst.stat().st_size > 1000:
            n_cached += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"{BASE_URL}/{scn}/{prefix}_{sim}.csv"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read()
        if not raw.startswith(b"elapsedTime_s") and b"elapsedTime_s" not in raw[:512]:
            raise RuntimeError(f"Unexpected CSV header from {url}")
        dst.write_bytes(raw)
        n_dl += 1
        print(f"[lunar-fetch] {cfg.case_id}: {len(raw):,} B -> {dst.relative_to(REPO_ROOT)}")
    print(f"[lunar-fetch] Ready: {n_dl} downloaded, {n_cached} cached ({n_dl + n_cached} total).")


if __name__ == "__main__":
    fetch_lunar_reference()
