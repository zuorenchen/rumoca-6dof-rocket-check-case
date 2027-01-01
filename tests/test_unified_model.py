"""Tests for the hybrid RigidBody6DOF plant (all-in-one & lean builds) and per-case TOML configs."""

from __future__ import annotations

import functools
import math
from pathlib import Path

import numpy as np
import pytest

from sim.py.case_config import find_case_toml, load_all_case_configs, load_case_config
from sim.py.plant_wrapper import CPlant
from sim.py.run_nesc import ZERO_UNIFIED_INPUTS, _filter_plant_params
from validation.nesc.metrics import ORBITAL_CASE_IDS, PASSIVE_CASE_IDS

REPO_ROOT = Path(__file__).resolve().parent.parent
MOON_GM_M3_S2 = 4.9028001184575496e12


@functools.lru_cache(maxsize=None)
def _plant(short: str) -> CPlant:
    return CPlant.from_build(short)


def test_all_37_case_tomls_load_cleanly() -> None:
    configs = load_all_case_configs()
    expected = set(PASSIVE_CASE_IDS) | {"Atmos_17"} | set(ORBITAL_CASE_IDS)
    assert expected.issubset(configs.keys())
    assert len(expected) == 37
    for cid in expected:
        cfg = configs[cid]
        assert cfg.category in {"atmosphere", "orbital"}
        assert cfg.t_end_s > 0.0
        assert cfg.dt_out_s > 0.0
        r0, v0, q0, w0 = cfg.build_initial_state()
        assert r0.shape == (3,) and v0.shape == (3,) and q0.shape == (4,) and w0.shape == (3,)
        assert np.all(np.isfinite(np.concatenate([r0, v0, q0, w0])))


def test_hybrid_lean_codegen_sizes() -> None:
    atmos_c = REPO_ROOT / "build" / "c_unified_atmos" / "RocketModel_Plant_RigidBody6DOF_Atmos_ode.c"
    rocket_c = REPO_ROOT / "build" / "c_unified_rocket" / "RocketModel_Plant_RigidBody6DOF_Rocket_ode.c"
    orbital_c = REPO_ROOT / "build" / "c_unified_orbital" / "RocketModel_Plant_RigidBody6DOF_Orbital_ode.c"
    unified_c = REPO_ROOT / "build" / "c_unified" / "RocketModel_Plant_RigidBody6DOF_ode.c"
    assert atmos_c.stat().st_size < 400_000, f"unified_atmos bloated: {atmos_c.stat().st_size} B"
    assert rocket_c.stat().st_size < 550_000, f"unified_rocket bloated: {rocket_c.stat().st_size} B"
    assert orbital_c.stat().st_size < unified_c.stat().st_size


@pytest.mark.parametrize("case_id", PASSIVE_CASE_IDS)
def test_unified_and_lean_atmos_match_passive_plants(case_id: str) -> None:
    is_brick = case_id in ("Atmos_02", "Atmos_03")
    spec = _plant("brick" if is_brick else "sphere")
    cfg = load_case_config(find_case_toml(case_id))
    r0, v0, q0, w0 = cfg.build_initial_state()
    x13 = np.concatenate([r0, v0, q0, w0])
    x14 = np.concatenate([x13, [float(cfg.model_params["m_start"])]])
    raw = {**ZERO_UNIFIED_INPUTS, **cfg.model_params, "r_start": r0, "v_start": v0, "q_start": q0, "omega_start": w0}
    spec_keys = {"CD", "use_spherical_earth", "earth_omega", "gravity_j2_scale", "wind_e0_mps", "wind_e_slope"}
    if is_brick:
        spec_keys |= {"Clp", "Cmq", "Cnr"}
    p_s = spec.make_params({**{k: v for k, v in cfg.model_params.items() if k in spec_keys}, "r_start": r0, "v_start": v0, "q_start": q0, "omega_start": w0})
    dx_s = spec.rhs(5.0, x13, p_s)

    for target, x in (("unified", x14), ("unified_atmos", x13)):
        pl = _plant(target)
        p = pl.make_params(_filter_plant_params(pl, raw))
        dx = pl.rhs(5.0, x, p)
        if pl.n_state == 14:
            assert dx[13] == 0.0
        assert np.max(np.abs(dx[:13] - dx_s)) <= 1e-12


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
        **ZERO_UNIFIED_INPUTS,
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
        **ZERO_UNIFIED_INPUTS,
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
        p = pl.make_params(_filter_plant_params(pl, raw))
        assert np.max(np.abs(pl.rhs(t, x, p) - dx_r)) <= 1e-12


@pytest.mark.parametrize("case_id", ORBITAL_CASE_IDS)
def test_unified_and_lean_orbital_match_orbital_plant(case_id: str) -> None:
    orb = _plant("orbital")
    cfg = load_case_config(find_case_toml(case_id))
    r0, v0, q0, w0 = cfg.build_initial_state()
    x13 = np.concatenate([r0, v0, q0, w0])
    x14 = np.concatenate([x13, [float(cfg.model_params["m_start"])]])
    wrench = cfg.pulses[0].wrench if cfg.pulses else {}
    t_test = cfg.pulses[0].t_on_s + 10.0 if cfg.pulses else 1234.0
    raw = {**ZERO_UNIFIED_INPUTS, **cfg.model_params, **wrench, "r_start": r0, "v_start": v0, "q_start": q0, "omega_start": w0}
    orb_keys = {
        "grav_order", "use_third_body", "use_grav_gradient", "atmos_mode",
        "rho_fixed", "f107", "f107_bar", "ap", "jd_utc0", "leap_s", "dut1",
        "CD", "qnorm_gain", "mass_kg", "Ixx", "Iyy", "Izz", "Ixy", "Iyz", "Izx", "S_ref_m2",
    }
    orb_u = {k: v for k, v in ZERO_UNIFIED_INPUTS.items() if k.startswith(("F_", "M_"))}
    p_o = orb.make_params({**orb_u, **{k: v for k, v in cfg.model_params.items() if k in orb_keys}, **wrench, "r_start": r0, "v_start": v0, "q_start": q0, "omega_start": w0})
    dx_o = orb.rhs(t_test, x13, p_o)

    for target, x in (("unified", x14), ("unified_orbital", x13)):
        pl = _plant(target)
        p = pl.make_params(_filter_plant_params(pl, raw))
        dx = pl.rhs(t_test, x, p)
        if pl.n_state == 14:
            assert dx[13] == 0.0
        assert np.max(np.abs(dx[:13] - dx_o)) <= 1e-12


def test_unified_phase4_lunar_and_sensor_hooks() -> None:
    u = _plant("unified")
    r0 = np.array([1837400.0, 0.0, 0.0])
    v0 = np.array([0.0, 1633.5, 0.0])
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    w0 = np.array([0.01, -0.02, 0.03])
    rs = np.array([0.5, 1.0, -2.0])
    x = np.concatenate([r0, v0, q0, w0, [5000.0]])
    p = u.make_params({
        **ZERO_UNIFIED_INPUTS,
        "env_mode": 2.0,
        "aero_mode": 3.0,
        "prop_mode": 0.0,
        "mu_central": MOON_GM_M3_S2,
        "mass_kg": 5000.0,
        "m_start": 5000.0,
        "r_sensor_b": rs,
        "r_start": r0,
        "v_start": v0,
        "q_start": q0,
        "omega_start": w0,
    })
    dx = u.rhs(0.0, x, p)
    expected_a = -MOON_GM_M3_S2 / (np.linalg.norm(r0) ** 3) * r0
    assert np.allclose(dx[3:6], expected_a, atol=1e-12)
    assert dx[13] == 0.0

    y = u.refresh(0.0, x, p)
    rs_eci = y[u.y_slot("r_sensor_eci") : u.y_slot("r_sensor_eci") + 3]
    vs_eci = y[u.y_slot("v_sensor_eci") : u.y_slot("v_sensor_eci") + 3]
    assert np.allclose(rs_eci, r0 + rs, atol=1e-12)
    assert np.allclose(vs_eci, v0 + np.cross(w0, rs), atol=1e-12)
    rho = y[u.y_slot("rho_kg_m3")]
    assert math.isclose(float(rho), 0.0, abs_tol=0.0)
