"""End-to-end validation assertions against NASA NESC 2015 check-case datasets."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from compare import compare_case17, compare_passive_case


@pytest.mark.parametrize("case_id,max_allowed_ft", [
    ("Atmos_01", 1.0),
    ("Atmos_02", 1.0),
    ("Atmos_03", 1.0),
    ("Atmos_04", 1.0),
    ("Atmos_05", 1.0),
    ("Atmos_06", 2.0),
    ("Atmos_07", 1.0),
    ("Atmos_08", 1.0),
    ("Atmos_09", 5.0),
    ("Atmos_10", 5.0),
])
def test_passive_cases_match_nesc_ensemble(case_id: str, max_allowed_ft: float) -> None:
    res = compare_passive_case(case_id)
    best = min(s["final_pos_err_ft"] for s in res["sims"])
    assert best <= max_allowed_ft, f"{case_id} best final error {best:.3f} ft > {max_allowed_ft} ft"
    if case_id in ("Atmos_02", "Atmos_03"):
        sim04 = next(s for s in res["sims"] if s["sim"].endswith("sim_04"))
        assert sim04["max_rate_err_deg_s"] <= 0.1, (
            f"{case_id} max rate err {sim04['max_rate_err_deg_s']:.4f} deg/s > 0.1 deg/s"
        )
        assert sim04["max_euler_err_deg"] <= 0.5, (
            f"{case_id} max Euler err {sim04['max_euler_err_deg']:.4f} deg > 0.5 deg"
        )


def test_case17_matches_sim04_within_target_band() -> None:
    c17 = compare_case17()
    py_end = float(c17["dr_py_04"][-1])
    c_end = float(c17["dr_c_04"][-1])
    py_vs_c = float(c17["dr_py_c"][-1])
    assert py_end <= 22.0, f"Python DOP853 vs SIM 04 final error {py_end:.3f} ft > 22 ft"
    assert c_end <= 22.0, f"Native C99 vs SIM 04 final error {c_end:.3f} ft > 22 ft"
    assert py_vs_c <= 1.0, f"Python vs C99 parity {py_vs_c:.3f} ft > 1 ft"
    assert c17["col_report"]["eulerAngle_deg_Pitch"]["py_vs_04"][0] <= 0.01
