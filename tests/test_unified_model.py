"""Tests for the unified 14-state RigidBody6DOF plant and per-case TOML configs."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sim.py.case_config import find_case_toml, load_all_case_configs, load_case_config
from sim.py.plant_wrapper import CPlant
from sim.py.run_nesc import ZERO_UNIFIED_INPUTS
from validation.nesc.metrics import ORBITAL_CASE_IDS, PASSIVE_CASE_IDS

MOON_GM_M3_S2 = 4.9028001184575496e12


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


@pytest.mark.parametrize("case_id", PASSIVE_CASE_IDS)
def test_unified_matches_passive_plants(case_id: str) -> None:
    u = CPlant.from_build("unified")
    is_brick = case_id in ("Atmos_02", "Atmos_03")
    spec = CPlant.from_build("brick" if is_brick else "sphere")
    cfg = load_case_config(find_case_toml(case_id))
    r0, v0, q0, w0 = cfg.build_initial_state()
    x_u = np.concatenate([r0, v0, q0, w0, [float(cfg.model_params["m_start"])]])
    x_s = np.concatenate([r0, v0, q0, w0])
    p_u = u.make_params({**ZERO_UNIFIED_INPUTS, **cfg.model_params, "r_start": r0, "v_start": v0, "q_start": q0, "omega_start": w0})
    spec_keys = {"CD", "use_spherical_earth", "earth_omega", "gravity_j2_scale", "wind_e0_mps", "wind_e_slope"}
    if is_brick:
        spec_keys |= {"Clp", "Cmq", "Cnr"}
    p_s = spec.make_params({**{k: v for k, v in cfg.model_params.items() if k in spec_keys}, "r_start": r0, "v_start": v0, "q_start": q0, "omega_start": w0})
    dx_u = u.rhs(5.0, x_u, p_u)
    dx_s = spec.rhs(5.0, x_s, p_s)
    assert dx_u[13] == 0.0
    assert np.max(np.abs(dx_u[:13] - dx_s)) <= 1e-12


@pytest.mark.parametrize(
    "t,m_val,s1,s2,stg",
    [
        (10.0, 260000.0, 1.0, 0.0, 0.0),
        (60.0, 134000.0, 0.0, 0.0, 0.0),
        (150.0, 70000.0, 0.0, 1.0, 1.0),
    ],
)
def test_unified_matches_rocket_case17(t: float, m_val: float, s1: float, s2: float, stg: float) -> None:
    u = CPlant.from_build("unified")
    rkt = CPlant.from_build("rocket")
    cfg = load_case_config(find_case_toml("Atmos_17"))
    r0, v0, q0, w0 = cfg.build_initial_state()
    x = np.concatenate([
        r0 + np.array([2000.0, 1000.0, 0.0]),
        v0 + np.array([150.0, 200.0, 10.0]),
        q0,
        w0 + np.array([0.0, -0.01, 0.0]),
        [m_val],
    ])
    p_u = u.make_params({
        **ZERO_UNIFIED_INPUTS,
        **cfg.model_params,
        "stage1_cmd": s1,
        "stage2_cmd": s2,
        "staged_cmd": stg,
        "r_start": r0,
        "v_start": v0,
        "q_start": q0,
        "omega_start": w0,
    })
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
    assert np.max(np.abs(u.rhs(t, x, p_u) - rkt.rhs(t, x, p_r))) <= 1e-12


@pytest.mark.parametrize("case_id", ORBITAL_CASE_IDS)
def test_unified_matches_orbital_plant(case_id: str) -> None:
    u = CPlant.from_build("unified")
    orb = CPlant.from_build("orbital")
    cfg = load_case_config(find_case_toml(case_id))
    r0, v0, q0, w0 = cfg.build_initial_state()
    x_u = np.concatenate([r0, v0, q0, w0, [float(cfg.model_params["m_start"])]])
    x_o = np.concatenate([r0, v0, q0, w0])
    wrench = cfg.pulses[0].wrench if cfg.pulses else {}
    t_test = cfg.pulses[0].t_on_s + 10.0 if cfg.pulses else 1234.0
    p_u = u.make_params({**ZERO_UNIFIED_INPUTS, **cfg.model_params, **wrench, "r_start": r0, "v_start": v0, "q_start": q0, "omega_start": w0})
    orb_keys = {
        "grav_order", "use_third_body", "use_grav_gradient", "atmos_mode",
        "rho_fixed", "f107", "f107_bar", "ap", "jd_utc0", "leap_s", "dut1",
        "CD", "qnorm_gain", "mass_kg", "Ixx", "Iyy", "Izz", "Ixy", "Iyz", "Izx", "S_ref_m2",
    }
    orb_u = {k: v for k, v in ZERO_UNIFIED_INPUTS.items() if k.startswith(("F_", "M_"))}
    p_o = orb.make_params({**orb_u, **{k: v for k, v in cfg.model_params.items() if k in orb_keys}, **wrench, "r_start": r0, "v_start": v0, "q_start": q0, "omega_start": w0})
    dx_u = u.rhs(t_test, x_u, p_u)
    dx_o = orb.rhs(t_test, x_o, p_o)
    assert dx_u[13] == 0.0
    assert np.max(np.abs(dx_u[:13] - dx_o)) <= 1e-12


def test_unified_phase4_lunar_and_sensor_hooks() -> None:
    u = CPlant.from_build("unified")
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
