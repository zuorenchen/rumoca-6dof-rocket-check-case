"""Tests verifying minimal state counts, multi-target Rumoca codegen, CasADi Jacobians, and JAX vmap/AD."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import casadi as ca
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import rumoca

from sim.py.ic_builder import build_eci_ic

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELICA_ROOT = REPO_ROOT
BUILD_DIR = REPO_ROOT / "build"


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    "rel_mo,qname,expected_n_states",
    [
        ("RocketModel/Plant/RigidBody6DOF.mo", "RocketModel.Plant.RigidBody6DOF", 14),
        (None, "RocketModel.Plant.RigidBody6DOF_Atmos", 13),
        (None, "RocketModel.Plant.RigidBody6DOF_Rocket", 14),
        (None, "RocketModel.Plant.RigidBody6DOF_Orbital", 13),
        ("RocketModel/Plant/RocketPlant6DOF.mo", "RocketModel.Plant.RocketPlant6DOF", 14),
        ("RocketModel/Plant/PassiveSphere6DOF.mo", "RocketModel.Plant.PassiveSphere6DOF", 13),
        ("RocketModel/Plant/PassiveBrick6DOF.mo", "RocketModel.Plant.PassiveBrick6DOF", 13),
        ("RocketModel/Plant/OrbitalSpacecraft6DOF.mo", "RocketModel.Plant.OrbitalSpacecraft6DOF", 13),
        ("RocketModel/Plant/RocketPyPlant6DOF.mo", "RocketModel.Plant.RocketPyPlant6DOF", 13),
        (None, "RocketModel.Plant.RocketPlant6DOF_Autonomous", 25),
        (None, "RocketModel.Plant.RocketPlant6DOF_TwoStageLV", 42),
        ("RocketModel/Navigation/StrapdownINS.mo", "RocketModel.Navigation.StrapdownINS", 16),
    ],
)
def test_minimal_states_and_all_targets_compile(
    rel_mo: str | None, qname: str, expected_n_states: int
) -> None:
    from sim.py.build_plants import INLINE_SOURCES

    sess = rumoca.Session(roots=[str(MODELICA_ROOT)])
    short = {
        "RigidBody6DOF": "unified",
        "RigidBody6DOF_Atmos": "unified_atmos",
        "RigidBody6DOF_Rocket": "unified_rocket",
        "RigidBody6DOF_Orbital": "unified_orbital",
        "RocketPlant6DOF": "rocket",
        "PassiveSphere6DOF": "sphere",
        "PassiveBrick6DOF": "brick",
        "OrbitalSpacecraft6DOF": "orbital",
        "RocketPyPlant6DOF": "rocketpy",
        "RocketPlant6DOF_Autonomous": "autonomous_rocket",
        "RocketPlant6DOF_TwoStageLV": "two_stage_lv_rocket",
        "StrapdownINS": "ins",
    }[qname.split(".")[-1]]
    if rel_mo is not None:
        model = sess.load(str(MODELICA_ROOT / rel_mo), model=qname)
    else:
        model = sess.loads(INLINE_SOURCES[short], model=qname)
    st = model.structure()
    assert st.is_balanced and st.is_matched and st.n_algebraic_loops == 0
    for tgt in ("c-ode", "casadi-ode", "jax-ode", "rust-fixed-ode"):
        rendered = model.render(tgt)
        assert len(rendered) > 1000
    # Verify exact scalar state count via generated C header
    hdr = (BUILD_DIR / f"c_{short}" / f"{qname.replace('.', '_')}_ode.h").read_text()
    assert f"DERIVATIVE_LEN = {expected_n_states}" in hdr


def test_casadi_symbolic_jacobians_table_and_smooth() -> None:
    mod = _load_mod(BUILD_DIR / "casadi" / "RocketPlant6DOF_casadi.py", "rocket_ca")
    rhs = mod.rhs
    assert isinstance(rhs, ca.Function)
    r0, v0, q0, w0 = build_eci_ic(
        0.0, 0.0, 0.0, (0.0, 0.0, -0.32808399), (0.0, 55.22, 90.0), (0.0, 0.0, 0.0)
    )
    # Use a mid-flight atmospheric point (nonzero airspeed, non-boundary alpha)
    x_val = np.concatenate([r0 + np.array([2000.0, 1000.0, 0.0]), v0 + np.array([150.0, 200.0, 10.0]), q0, w0 + np.array([0.0, -0.01, 0.0]), [260000.0]])
    u_val = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    t_sym = ca.MX.sym("t")
    x_sym = ca.MX.sym("x", 14)
    u_sym = ca.MX.sym("u", 9)
    n_p = int(rhs.size1_in(3))
    p_sym = ca.MX.sym("p", n_p)
    xdot = rhs(t_sym, x_sym, u_sym, p_sym)
    Jx_fn = ca.Function("Jx", [t_sym, x_sym, u_sym, p_sym], [ca.jacobian(xdot, x_sym)])
    Ju_fn = ca.Function("Ju", [t_sym, x_sym, u_sym, p_sym], [ca.jacobian(xdot, u_sym)])

    p_def = np.array(mod.DEFAULT_P, dtype=float)
    assert n_p == len(p_def)
    assert int(rhs.size1_in(2)) == 9
    # Test both exact tables (use_smooth_aero = 0) and smooth surrogate (use_smooth_aero = 1)
    for smooth in (0.0, 1.0):
        p_val = p_def.copy()
        p_val[-1] = smooth
        Jx = np.array(Jx_fn(10.0, x_val, u_val, p_val))
        Ju = np.array(Ju_fn(10.0, x_val, u_val, p_val))
        assert Jx.shape == (14, 14) and np.all(np.isfinite(Jx))
        assert Ju.shape == (14, 9) and np.all(np.isfinite(Ju))
        assert np.linalg.norm(Ju[:, 3:6]) > 0.0  # F_ctrl_bx..bz affects vdot
        assert np.linalg.norm(Ju[:, 6:9]) > 0.0  # M_ctrl_bx..bz affects omegadot


def test_jax_jit_vmap_and_jacfwd() -> None:
    mod = _load_mod(BUILD_DIR / "jax" / "RocketPlant6DOF_jax.py", "rocket_jax")
    rhs = mod.rhs
    assert mod.N_U == 9
    r0, v0, q0, w0 = build_eci_ic(
        0.0, 0.0, 0.0, (0.0, 0.0, -0.32808399), (0.0, 55.22, 90.0), (0.0, 0.0, 0.0)
    )
    x_val = jnp.array(np.concatenate([r0 + np.array([2000.0, 1000.0, 0.0]), v0 + np.array([150.0, 200.0, 10.0]), q0, w0 + np.array([0.0, -0.01, 0.0]), [260000.0]]), dtype=jnp.float64)
    u_val = jnp.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
    p_val = jnp.array(mod.DEFAULT_P, dtype=jnp.float64)

    batch = jnp.tile(x_val, (16, 1))
    out = jax.jit(jax.vmap(lambda x: rhs(10.0, x, u_val, p_val)))(batch)
    assert out.shape == (16, 14) and bool(jnp.all(jnp.isfinite(out)))

    jac = jax.jit(jax.jacfwd(lambda x: rhs(10.0, x, u_val, p_val)))(x_val)
    assert jac.shape == (14, 14) and bool(jnp.all(jnp.isfinite(jac)))


def test_orbital_casadi_and_jax_ad() -> None:
    ca_mod = _load_mod(BUILD_DIR / "casadi" / "OrbitalSpacecraft6DOF_casadi.py", "orbital_ca")
    jx_mod = _load_mod(BUILD_DIR / "jax" / "OrbitalSpacecraft6DOF_jax.py", "orbital_jax")
    assert int(ca_mod.rhs.size1_in(2)) == 6
    assert jx_mod.N_U == 6

    p_names = list(ca_mod.PARAM_NAMES)
    p_val = np.array(ca_mod.DEFAULT_P, dtype=float)
    overrides = {
        "CD": 2.0,
        "grav_order": 8.0,
        "use_third_body": 1.0,
        "use_grav_gradient": 1.0,
        "atmos_mode": 2.0,
    }
    for k, v in overrides.items():
        p_val[p_names.index(k)] = v

    r0 = np.array([-4315967.74, 960356.20, 5167269.53])
    v0 = np.array([129.091037, -7491.513855, 1452.515654])
    q0 = np.array([1.0, 0.0, 0.0, 0.0])
    w0 = np.array([0.0, -0.001122, 0.0])
    x_val = np.concatenate([r0, v0, q0, w0])
    u_val = np.zeros(6)

    t_sym = ca.MX.sym("t")
    x_sym = ca.MX.sym("x", 13)
    u_sym = ca.MX.sym("u", 6)
    p_sym = ca.MX.sym("p", len(p_val))
    xdot = ca_mod.rhs(t_sym, x_sym, u_sym, p_sym)
    Jx = np.array(ca.Function("Jx_orb", [t_sym, x_sym, u_sym, p_sym], [ca.jacobian(xdot, x_sym)])(60.0, x_val, u_val, p_val))
    Ju = np.array(ca.Function("Ju_orb", [t_sym, x_sym, u_sym, p_sym], [ca.jacobian(xdot, u_sym)])(60.0, x_val, u_val, p_val))
    assert Jx.shape == (13, 13) and np.all(np.isfinite(Jx))
    assert Ju.shape == (13, 6) and np.all(np.isfinite(Ju))
    assert np.linalg.norm(Ju[:, :3]) > 0.0
    assert np.linalg.norm(Ju[:, 3:]) > 0.0

    xj = jnp.array(x_val, dtype=jnp.float64)
    uj = jnp.array(u_val, dtype=jnp.float64)
    pj = jnp.array(p_val, dtype=jnp.float64)
    out = jax.jit(jax.vmap(lambda x: jx_mod.rhs(60.0, x, uj, pj)))(jnp.tile(xj, (4, 1)))
    assert out.shape == (4, 13) and bool(jnp.all(jnp.isfinite(out)))
    jac = jax.jit(jax.jacfwd(lambda x: jx_mod.rhs(60.0, x, uj, pj)))(xj)
    assert jac.shape == (13, 13) and bool(jnp.all(jnp.isfinite(jac)))


def test_rocketpy_plant_casadi_and_jax_ad() -> None:
    ca_mod = _load_mod(BUILD_DIR / "casadi" / "RocketPyPlant6DOF_casadi.py", "rocketpy_ca")
    jx_mod = _load_mod(BUILD_DIR / "jax" / "RocketPyPlant6DOF_jax.py", "rocketpy_jax")
    assert int(ca_mod.rhs.size1_in(2)) == 7
    assert jx_mod.N_U == 7

    p_val = np.array(ca_mod.DEFAULT_P, dtype=float)
    r0, v0, q0, w0 = build_eci_ic(40.0, -8.0, 3000.0, (20.0, 10.0, -300.0), (0.0, 84.0, 133.0), (0.5, -0.1, 0.05))
    x_val = np.concatenate([r0, v0, q0, w0])
    u_val = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    t_sym = ca.MX.sym("t")
    x_sym = ca.MX.sym("x", 13)
    u_sym = ca.MX.sym("u", 7)
    p_sym = ca.MX.sym("p", len(p_val))
    xdot = ca_mod.rhs(t_sym, x_sym, u_sym, p_sym)
    Jx = np.array(ca.Function("Jx_rp", [t_sym, x_sym, u_sym, p_sym], [ca.jacobian(xdot, x_sym)])(1.0, x_val, u_val, p_val))
    Ju = np.array(ca.Function("Ju_rp", [t_sym, x_sym, u_sym, p_sym], [ca.jacobian(xdot, u_sym)])(1.0, x_val, u_val, p_val))
    assert Jx.shape == (13, 13) and np.all(np.isfinite(Jx))
    assert Ju.shape == (13, 7) and np.all(np.isfinite(Ju))
    assert np.linalg.norm(Ju[:, 1:4]) > 0.0  # F_aero_ext_bx..bz sensitivity
    assert np.linalg.norm(Ju[:, 4:7]) > 0.0  # M_aero_ext_bx..bz sensitivity

    xj = jnp.array(x_val, dtype=jnp.float64)
    uj = jnp.array(u_val, dtype=jnp.float64)
    pj = jnp.array(p_val, dtype=jnp.float64)
    out = jax.jit(jax.vmap(lambda x: jx_mod.rhs(1.0, x, uj, pj)))(jnp.tile(xj, (4, 1)))
    assert out.shape == (4, 13) and bool(jnp.all(jnp.isfinite(out)))
    jac = jax.jit(jax.jacfwd(lambda x: jx_mod.rhs(1.0, x, uj, pj)))(xj)
    assert jac.shape == (13, 13) and bool(jnp.all(jnp.isfinite(jac)))


def test_strapdown_ins_ad_and_c_jacobians() -> None:
    from controller import gnc as gc
    from rocket_params import RE_WGS84

    backend = gc.RumocaINSBackend()
    assert backend._c_jac_lib is not None
    x0 = np.array(
        [RE_WGS84, 0.0, 0.0, 0.0, 465.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1e-5, -2e-5, 1e-5, 1e-3, -1e-3, 5e-4],
        dtype=np.float64,
    )
    u = np.array([20.0, 0.1, -0.2, 0.01, -0.02, 0.005], dtype=np.float64)
    p_base = backend.make_params(np.array([0.5, 0.0, -1.5]), tau_bg_s=3600.0, tau_ba_s=3600.0)
    dt = 0.005

    # Exact C vs CasADi GPS observation parity
    h_c = backend.h_gps(0.0, x0, u, p_base)
    h_ca = np.array(backend.h_gps_ca(0.0, x0, u, p_base[: backend.n_p]), dtype=np.float64).ravel()
    assert np.max(np.abs(h_c - h_ca)) < 1e-12

    # Exact C vs CasADi AD discrete Jacobians (Phi_15, Gamma_15, H_6x15)
    phi_c, gam_c = backend.phi_gamma(0.0, dt, x0, u, p_base)
    h_jac_c = backend.h_jac(0.0, x0, u, p_base)
    phi_ca, gam_ca = backend.phi_gamma_fn(0.0, dt, x0, u, p_base[: backend.n_p])
    h_jac_ca = backend.h_jac_fn(0.0, x0, u, p_base[: backend.n_p])
    assert np.max(np.abs(phi_c - np.array(phi_ca))) < 1e-14
    assert np.max(np.abs(gam_c - np.array(gam_ca))) < 1e-14
    assert np.max(np.abs(h_jac_c - np.array(h_jac_ca))) < 1e-14

    # Analytical RK2 kinematic sensitivities
    assert abs(phi_c[0, 12] + 0.5 * dt * dt) < 1e-12  # dr_x / db_ax
    assert abs(gam_c[0, 0] - 0.5 * dt * dt) < 1e-12  # dr_x / df_x

    # Central FD check on H_6x15 near origin (avoids r=6.378e6 float64 cancellation)
    x_near = x0.copy()
    x_near[0:3] = np.array([100.0, -50.0, 25.0])
    h_n = backend.h_jac(0.0, x_near, u, p_base)
    eps = 1e-6
    for j in range(15):
        dx = np.zeros(15)
        dx[j] = eps
        fd = (
            backend.h_gps(0.0, gc.boxplus(x_near, dx), u, p_base)
            - backend.h_gps(0.0, gc.boxplus(x_near, -dx), u, p_base)
        ) / (2.0 * eps)
        assert np.max(np.abs(h_n[:, j] - fd)) < 1e-6
