"""TwoStageLV-class LOX/RP-1 vehicle: flex, slosh, throttle, notch closed-loop tests."""

from __future__ import annotations

import dataclasses

import pytest

import examples.ascent as ato
from controller.gnc.specs import get_vehicle_specs
from sim.py.plant_wrapper import CPlant


@pytest.fixture(scope="module")
def plant() -> CPlant:
    return CPlant.from_build("two_stage_lv_rocket")


def test_two_stage_lv_plant_has_42_states_and_feature_flags(plant: CPlant) -> None:
    assert plant.n_state == 42
    for name in ("tvc", "imu", "gps", "throttle", "slosh", "flex"):
        assert plant.p_slot(f"{name}.enabled") is not None


def test_two_stage_lv_vehicle_specs_sane() -> None:
    cfg = get_vehicle_specs("two_stage_lv")[0]
    assert cfg.s1_thrust_n > 0.0 and cfg.s1_m_empty < cfg.s1_m_full


@pytest.fixture(scope="module")
def nominal() -> dict:
    return ato.run_closed_loop_ascent_to_orbit(vehicle="two_stage_lv", nav_filter="mekf", t_end=28800.0)


def test_nominal_reaches_400km_circular_orbit(nominal: dict) -> None:
    r = nominal
    assert not r["impacted"]
    assert r["min_orb_alt_km"] > 380.0
    assert 380.0 < r["max_orb_alt_km"] < 420.0
    assert r["prop_margin_kg"] > 0.0
    assert r["max_ax_g"] <= 4.7
    assert r["n_orbits"] >= 3.0
    assert r["rel_e_j2_drift"] < 1e-10


def test_all_flex_slosh_on_reaches_orbit_and_bounded() -> None:
    r = ato.run_closed_loop_ascent_to_orbit(
        vehicle="two_stage_lv", nav_filter="mekf", t_end=28800.0, enable_slosh=True, enable_flex=True
    )
    assert not r["impacted"]
    assert r["min_orb_alt_km"] > 380.0
    assert r["max_slosh_disp_m"] < 0.29
    assert r["max_flex_tip_m"] < 0.15


def test_notch_reduces_flex_response() -> None:
    kw = {"vehicle": "two_stage_lv", "nav_filter": "mekf", "t_end": 1000.0, "enable_flex": True}
    on = ato.run_closed_loop_ascent_to_orbit(notch_enabled=True, **kw)
    off = ato.run_closed_loop_ascent_to_orbit(notch_enabled=False, **kw)
    assert on["max_flex_tip_m"] < off["max_flex_tip_m"]


def test_ukf_matches_mekf_orbit(nominal: dict) -> None:
    u = ato.run_closed_loop_ascent_to_orbit(vehicle="two_stage_lv", nav_filter="ukf", t_end=28800.0)
    assert not u["impacted"]
    assert abs(u["max_orb_alt_km"] - nominal["max_orb_alt_km"]) < 5.0


def test_nesc_default_unchanged() -> None:
    r = ato.run_closed_loop_ascent_to_orbit(nav_filter="mekf")
    assert r["t_bo1"] == pytest.approx(37.385, abs=1e-9)
    assert r["t_bo2"] == pytest.approx(332.295, abs=1e-9)
    assert r["nav_pos_rmse_m"] == pytest.approx(1.299576384402659, rel=1e-12)


def test_dataclass_override_api() -> None:
    cfg = dataclasses.replace(get_vehicle_specs("two_stage_lv")[0])
    assert cfg == get_vehicle_specs("two_stage_lv")[0]
