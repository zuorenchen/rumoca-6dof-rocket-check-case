"""Verification tests for two-stage rocket ascent-to-orbit continuation in RocketPlant6DOF."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import run_ascent_to_orbit as ato  # noqa: E402


def test_nominal_case17_continuation_reenters_earth() -> None:
    """Extending nominal NESC Case 17 (55.22 deg, 96.79 s coast) reaches ~6975 km apogee then impacts."""
    res = ato.run_launch_continuation(pitch_deg=55.22, coast_s=96.79, t_end=10000.0, stop_on_impact=True)
    bo = res["burnout_elements"]
    assert bo["eps_2body_j_kg"] < 0.0
    assert bo["hp_km"] < 0.0
    assert bo["ha_km"] > 6500.0
    assert res["impacted"] is True
    assert res["t_impact"] is not None and 2000.0 < res["t_impact"] < 10000.0


def test_two_stage_rocket_achieves_and_sustains_orbit(tmp_path: Path) -> None:
    """Unmodified RocketPlant6DOF launched at 54.0 deg with 160 s coast sustains 3+ closed orbits over 8 h."""
    res = ato.run_launch_continuation(pitch_deg=54.0, coast_s=160.0, t_end=28800.0, stop_on_impact=True)
    bo = res["burnout_elements"]

    assert res["impacted"] is False
    assert bo["eps_2body_j_kg"] < 0.0
    assert 0.0 < bo["ecc"] < 1.0
    assert bo["hp_km"] > 140.0
    assert res["min_orb_alt_km"] > 100.0
    assert res["n_orbits"] >= 3.0

    # Long-horizon J2 energy, angular-momentum, and quaternion-norm conservation
    assert res["rel_e_j2_drift"] < 1e-7
    assert res["rel_h_drift"] < 1e-10
    assert res["max_q_err_orb"] < 1e-9

    csv_path = tmp_path / "ascent_to_orbit.csv"
    ato.write_trajectory_csv(csv_path, res)
    assert csv_path.exists() and csv_path.stat().st_size > 1000
