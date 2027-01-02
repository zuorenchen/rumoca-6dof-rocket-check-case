"""Tests for the hybrid RigidBody6DOF plant (all-in-one & lean builds) and per-case TOML configs."""

from __future__ import annotations

import functools
import math
from pathlib import Path

import numpy as np
import pytest

from sim.py.case_config import find_case_toml, load_all_case_configs, load_case_config
from sim.py.plant_wrapper import CPlant
from validation.nesc.metrics import ORBITAL_CASE_IDS, PASSIVE_CASE_IDS

REPO_ROOT = Path(__file__).resolve().parent.parent
MOON_GM_M3_S2 = 4.9028001184575496e12


@functools.lru_cache(maxsize=None)
def _plant(short: str) -> CPlant:
    return CPlant.from_build(short)


def test_all_case_tomls_load_cleanly() -> None:
    configs = load_all_case_configs()
    expected_nesc = set(PASSIVE_CASE_IDS) | {"Atmos_17"} | set(ORBITAL_CASE_IDS)
    assert expected_nesc.issubset(configs.keys())
    assert len(expected_nesc) == 37
    lunar = [c for c in configs.values() if c.category == "lunar"]
    reentry = [c for c in configs.values() if c.category == "reentry"]
    assert len(lunar) == 17
    assert len(reentry) == 5
    for cfg in configs.values():
        assert cfg.category in {"atmosphere", "orbital", "lunar", "reentry"}
        if cfg.has_initial_state:
            assert cfg.t_end_s > 0.0
            assert cfg.dt_out_s > 0.0
            r0, v0, q0, w0 = cfg.build_initial_state()
            assert r0.shape == (3,) and v0.shape == (3,) and q0.shape == (4,) and w0.shape == (3,)
            assert np.all(np.isfinite(np.concatenate([r0, v0, q0, w0])))


def test_hybrid_lean_codegen_sizes() -> None:
    atmos_c = REPO_ROOT / "build" / "c_unified_atmos" / "RocketModel_Plant_RigidBody6DOF_Atmos_ode.c"
    rocket_c = REPO_ROOT / "build" / "c_unified_rocket" / "RocketModel_Plant_RigidBody6DOF_Rocket_ode.c"
    orbital_c = REPO_ROOT / "build" / "c_unified_orbital" / "RocketModel_Plant_RigidBody6DOF_Orbital_ode.c"
    hl20_c = REPO_ROOT / "build" / "c_unified_hl20" / "RocketModel_Plant_RigidBody6DOF_HL20_ode.c"
    lunar_c = REPO_ROOT / "build" / "c_unified_lunar" / "RocketModel_Plant_RigidBody6DOF_Lunar_ode.c"
    unified_c = REPO_ROOT / "build" / "c_unified" / "RocketModel_Plant_RigidBody6DOF_ode.c"
    assert atmos_c.stat().st_size < 400_000, f"unified_atmos bloated: {atmos_c.stat().st_size} B"
    assert rocket_c.stat().st_size < 550_000, f"unified_rocket bloated: {rocket_c.stat().st_size} B"
    assert orbital_c.stat().st_size < unified_c.stat().st_size
    assert hl20_c.stat().st_size < unified_c.stat().st_size
    assert lunar_c.stat().st_size < unified_c.stat().st_size


@pytest.mark.parametrize("case_id", PASSIVE_CASE_IDS)
def test_unified_matches_lean_atmos(case_id: str) -> None:
    cfg = load_case_config(find_case_toml(case_id))
    r0, v0, q0, w0 = cfg.build_initial_state()
    x13 = np.concatenate([r0, v0, q0, w0])
    x14 = np.concatenate([x13, [float(cfg.model_params["m_start"])]])
    raw = {**cfg.model_params, "r_start": r0, "v_start": v0, "q_start": q0, "omega_start": w0}

    lean = _plant("unified_atmos")
    uni = _plant("unified")
    dx_lean = lean.rhs(5.0, x13, lean.make_params(raw, ignore_unknown=True))
    dx_uni = uni.rhs(5.0, x14, uni.make_params(raw, ignore_unknown=True))
    assert dx_uni[13] == 0.0
    assert np.max(np.abs(dx_uni[:13] - dx_lean)) <= 1e-12


@pytest.mark.parametrize(
    "t,m_val,s1,s2,stg",
    [
        (10.0, 260000.0, 1.0, 0.0, 0.0),
        (60.0, 134000.0, 0.0, 0.0, 0.0),
        (150.0, 70000.0, 0.0, 1.0, 1.0),
    ],
)
def test_unified_and_lean_rocket_match_case17(t: float, m_val: float, s1: float, s2: float, stg: float) -> None:
    rkt = _plant("rocket")
    cfg = load_case_config(find_case_toml("Atmos_17"))
    r0, v0, q0, w0 = cfg.build_initial_state()
    x = np.concatenate([
        r0 + np.array([2000.0, 1000.0, 0.0]),
        v0 + np.array([150.0, 200.0, 10.0]),
        q0,
        w0 + np.array([0.0, -0.01, 0.0]),
        [m_val],
    ])
    raw = {
        **cfg.model_params,
        "stage1_cmd": s1,
        "stage2_cmd": s2,
        "staged_cmd": stg,
        "r_start": r0,
        "v_start": v0,
        "q_start": q0,
        "omega_start": w0,
    }
    p_r = rkt.make_params({
        "m_start": 314000.0,
        "k_jet": 0.5,
        "stage1_cmd": s1,
        "stage2_cmd": s2,
        "staged_cmd": stg,
        "r_start": r0,
        "v_start": v0,
        "q_start": q0,
        "omega_start": w0,
    })
    dx_r = rkt.rhs(t, x, p_r)
    for target in ("unified", "unified_rocket"):
        pl = _plant(target)
        p = pl.make_params(raw, ignore_unknown=True)
        assert np.max(np.abs(pl.rhs(t, x, p) - dx_r)) <= 1e-12


@pytest.mark.parametrize("case_id", ORBITAL_CASE_IDS)
def test_unified_matches_lean_orbital(case_id: str) -> None:
    cfg = load_case_config(find_case_toml(case_id))
    r0, v0, q0, w0 = cfg.build_initial_state()
    x13 = np.concatenate([r0, v0, q0, w0])
    x14 = np.concatenate([x13, [float(cfg.model_params["m_start"])]])
    wrench = cfg.pulses[0].wrench if cfg.pulses else {}
    t_test = cfg.pulses[0].t_on_s + 10.0 if cfg.pulses else 1234.0
    raw = {**cfg.model_params, **wrench, "r_start": r0, "v_start": v0, "q_start": q0, "omega_start": w0}

    lean = _plant("unified_orbital")
    uni = _plant("unified")
    dx_lean = lean.rhs(t_test, x13, lean.make_params(raw, ignore_unknown=True))
    dx_uni = uni.rhs(t_test, x14, uni.make_params(raw, ignore_unknown=True))
    assert dx_uni[13] == 0.0
    assert np.max(np.abs(dx_uni[:13] - dx_lean)) <= 1e-12


def test_unified_phase4_lunar_and_sensor_hooks() -> None:
    u = _plant("unified")
    lunar = _plant("unified_lunar")
    r0 = np.array([1837400.0, 0.0, 0.0])
    v0 = np.array([0.0, 1633.5, 0.0])
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    w0 = np.array([0.01, -0.02, 0.03])
    rs = np.array([0.5, 1.0, -2.0])
    x13 = np.concatenate([r0, v0, q0, w0])
    x14 = np.concatenate([x13, [5000.0]])
    raw = {
        "env_mode": 2.0,
        "aero_mode": 3.0,
        "prop_mode": 0.0,
        "mu_central": MOON_GM_M3_S2,
        "mass_kg": 5000.0,
        "m_start": 5000.0,
        "q_mp0": 1.0,
        "r_sensor_b": rs,
        "r_start": r0,
        "v_start": v0,
        "q_start": q0,
        "omega_start": w0,
    }
    p = u.make_params(raw, ignore_unknown=True)
    dx = u.rhs(0.0, x14, p)
    expected_a = -MOON_GM_M3_S2 / (np.linalg.norm(r0) ** 3) * r0
    assert np.allclose(dx[3:6], expected_a, atol=1e-12)
    assert dx[13] == 0.0

    dx_l = lunar.rhs(0.0, x13, lunar.make_params(raw, ignore_unknown=True))
    assert np.max(np.abs(dx[:13] - dx_l)) <= 1e-12

    y = u.refresh(0.0, x14, p)
    rs_eci = y[u.y_slot("r_sensor_eci") : u.y_slot("r_sensor_eci") + 3]
    vs_eci = y[u.y_slot("v_sensor_eci") : u.y_slot("v_sensor_eci") + 3]
    assert np.allclose(rs_eci, r0 + rs, atol=1e-12)
    assert np.allclose(vs_eci, v0 + np.cross(w0, rs), atol=1e-12)
    rho = y[u.y_slot("rho_kg_m3")]
    assert math.isclose(float(rho), 0.0, abs_tol=0.0)
