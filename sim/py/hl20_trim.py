"""6-DoF numerical trim solver and initial-state builder for NASA HL-20 on `unified_hl20`."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from rocket_params import G0_STD
from sim.py.hl20_aero import HL20AeroModel, HL20VehicleParams, load_hl20_params
from sim.py.ic_builder import dcm_to_quat, euler321_to_dcm, lla_to_ecef, ned_to_eci_dcm
from sim.py.plant_wrapper import CPlant

LAT0_RAD = math.radians(28.5728722)  # KSC / Cape Canaveral nominal latitude
LON0_RAD = math.radians(-80.6489808)


@dataclass(frozen=True)
class HL20TrimResult:
    mach: float
    alt_m: float
    tas_m_s: float
    qbar_pa: float
    alpha_deg: float
    gamma_deg: float
    de_deg: float
    dbfu_deg: float
    dbfl_deg: float
    controls_deg: np.ndarray
    CL: float
    CD: float
    CM_cm: float
    L_over_D: float
    normal_load_g: float
    qdot_rad_s2: float
    residual_norm: float
    x0: np.ndarray


def make_hl20_plant_params(
    plant: CPlant,
    vp: HL20VehicleParams | None = None,
    earth_omega: float = 0.0,
) -> np.ndarray:
    """Configure `unified_hl20` parameter vector for HL-20 reentry flight."""
    p = vp or load_hl20_params()
    return plant.make_params(
        {
            "env_mode": 0.0,
            "aero_mode": 3.0,
            "prop_mode": 0.0,
            "earth_omega": earth_omega,
            "use_spherical_earth": 0.0,
            "gravity_j2_scale": 1.0,
            "use_grav_gradient": 0.0,
            "mass_kg": p.mass_kg,
            "Ixx": p.Ixx_kg_m2,
            "Iyy": p.Iyy_kg_m2,
            "Izz": p.Izz_kg_m2,
            "Ixy": p.Ixy_kg_m2,
            "Iyz": p.Iyz_kg_m2,
            "Izx": p.Izx_kg_m2,
            "S_ref_m2": p.S_ref_m2,
            "b_span_m": p.b_span_m,
            "c_bar_m": p.c_bar_m,
            "dxcg_fwd_m": p.dxcg_fwd_m,
        },
        zero_nan_inputs=True,
    )


def build_hl20_state(
    alt_m: float,
    tas_m_s: float,
    alpha_deg: float,
    gamma_deg: float,
    heading_deg: float = 0.0,
    lat_rad: float = LAT0_RAD,
    lon_rad: float = LON0_RAD,
    earth_omega: float = 0.0,
) -> np.ndarray:
    """Build 13-element inertial state [r_eci, v_eci, q_ib, omega_b] from flight-path conditions."""
    alpha_r = math.radians(alpha_deg)
    gamma_r = math.radians(gamma_deg)
    hdg_r = math.radians(heading_deg)
    pitch_r = gamma_r + alpha_r

    r_eci = lla_to_ecef(lat_rad, lon_rad, alt_m)
    C_in = ned_to_eci_dcm(lat_rad, lon_rad)
    C_nb = euler321_to_dcm(0.0, pitch_r, hdg_r)
    q_ib = dcm_to_quat(C_in @ C_nb)

    v_ned = tas_m_s * np.array(
        [math.cos(gamma_r) * math.cos(hdg_r), math.cos(gamma_r) * math.sin(hdg_r), -math.sin(gamma_r)],
        dtype=np.float64,
    )
    v_eci = C_in @ v_ned + np.cross(np.array([0.0, 0.0, earth_omega], dtype=np.float64), r_eci)
    return np.concatenate([r_eci, v_eci, q_ib, np.zeros(3, dtype=np.float64)])


def _plant_us76_at_alt(
    plant: CPlant,
    p_ptr: object,
    y_rho: int,
    y_a: int,
    alt_m: float,
) -> tuple[float, float]:
    """Query US76 (rho, a_sound) directly from compiled `unified_hl20` (zero duplicate US76 code)."""
    x = build_hl20_state(alt_m, 100.0, 0.0, 0.0)
    y = plant.refresh_ptr(0.0, x, p_ptr)
    return float(y[y_rho]), float(y[y_a])


def solve_hl20_trim(
    plant: CPlant,
    aero: HL20AeroModel,
    mach: float,
    alpha_deg: float | None = None,
    alt_m: float | None = None,
    gamma_deg: float | None = None,
    dbfu_deg: float = 0.0,
    dbfl_deg: float = 0.0,
    vp: HL20VehicleParams | None = None,
    earth_omega: float = 0.0,
) -> HL20TrimResult:
    """Solve 1-g constant-dynamic-pressure steady glide trim matching NASA TM-107580 Appendix D.

    Supports two modes:
    - Specify `alt_m` (solve `alpha_deg`, `de_deg`, and equilibrium glide angle `gamma_deg`).
    - Specify `alpha_deg` (solve `alt_m`, `de_deg`, and equilibrium glide angle `gamma_deg`).
    If `gamma_deg` is provided, it overrides equilibrium `-atan(CD/CL)`.
    """
    p_veh = vp or load_hl20_params()
    p_vec = make_hl20_plant_params(plant, p_veh, earth_omega=earth_omega)
    p_ptr = plant.dptr(p_vec)
    slot_cl = plant.p_slot("CL_hl20_in")
    y_rho = plant.y_slot("rho_kg_m3")
    y_a = plant.y_slot("a_sound_m_s")

    def _eval_point(a_deg: float, de_deg: float, h_m: float, dbu_d: float = dbfu_deg) -> tuple[np.ndarray, float, float, float]:
        rho, a_sound = _plant_us76_at_alt(plant, p_ptr, y_rho, y_a, h_m)
        tas = mach * a_sound
        qbar = 0.5 * rho * tas * tas
        ctrl = np.array([dbu_d, dbu_d, dbfl_deg, dbfl_deg, de_deg, de_deg, 0.0, 0.0])
        c = aero.eval_si(a_deg, 0.0, mach, (0.0, 0.0, 0.0), tas, h_m, ctrl).copy()
        a_r = math.radians(a_deg)
        cz = -c[0] * math.cos(a_r) - c[1] * math.sin(a_r)
        cm_cm = c[4] + (p_veh.dxcg_fwd_m / p_veh.c_bar_m) * cz
        return c, tas, qbar, cm_cm

    def _unpack_pitch(p_cmd: float) -> tuple[float, float]:
        # [-30, 30] -> wing flaps; below -30 -> upper body flaps assist TEU (TM-107580 p. 16)
        if p_cmd >= -30.0:
            return p_cmd, dbfu_deg
        return -30.0, max(-60.0, dbfu_deg + (p_cmd + 30.0))

    def _residual(a_d: float, h_m: float, p_cmd: float) -> np.ndarray:
        de_d, dbu_d = _unpack_pitch(p_cmd)
        c, _tas, qbar, cm_cm = _eval_point(a_d, de_d, h_m, dbu_d)
        g_eq = math.atan2(-c[1], max(c[0], 1e-4)) if gamma_deg is None else math.radians(gamma_deg)
        lift_err = (qbar * p_veh.S_ref_m2 * c[0] - p_veh.mass_kg * G0_STD * math.cos(g_eq)) / (p_veh.mass_kg * G0_STD)
        return np.array([lift_err, cm_cm * 10.0], dtype=np.float64)

    if alt_m is not None:
        h_fix = float(alt_m)
        a_init = 8.0 if alpha_deg is None else float(alpha_deg)
        sol = least_squares(lambda u: _residual(float(u[0]), h_fix, float(u[1])), x0=[a_init, 0.0], bounds=([-2.0, -90.0], [20.0, 30.0]), xtol=1e-11, ftol=1e-11)
        a_star, h_star = float(sol.x[0]), h_fix
        de_star, dbfu_star = _unpack_pitch(float(sol.x[1]))
    elif alpha_deg is not None:
        a_fix = float(alpha_deg)
        h_guess = 10000.0 if mach < 1.2 else (20000.0 if mach < 3.0 else 30000.0)
        sol = least_squares(lambda u: _residual(a_fix, float(u[0]), float(u[1])), x0=[h_guess, 0.0], bounds=([500.0, -90.0], [32500.0, 30.0]), xtol=1e-11, ftol=1e-11)
        a_star, h_star = a_fix, float(sol.x[0])
        de_star, dbfu_star = _unpack_pitch(float(sol.x[1]))
    else:
        raise ValueError("Provide either alt_m or alpha_deg to solve_hl20_trim")

    ctrl_star = np.array([dbfu_star, dbfu_star, dbfl_deg, dbfl_deg, de_star, de_star, 0.0, 0.0], dtype=np.float64)
    c_star, tas_star, qbar_star, cm_cm_star = _eval_point(a_star, de_star, h_star, dbfu_star)
    gamma_star = math.degrees(math.atan2(-c_star[1], max(c_star[0], 1e-6))) if gamma_deg is None else float(gamma_deg)
    x0 = build_hl20_state(h_star, tas_star, a_star, gamma_star, earth_omega=earth_omega)

    # Verify exact angular acceleration on compiled `unified_hl20` plant
    p_vec[slot_cl : slot_cl + 6] = c_star
    dx0 = plant.rhs(0.0, x0, p_vec)
    qdot = float(dx0[11])
    lod = float(c_star[0] / max(c_star[1], 1e-9))
    nz_g = float(qbar_star * p_veh.S_ref_m2 * c_star[0] / (p_veh.mass_kg * G0_STD * max(math.cos(math.radians(gamma_star)), 1e-3)))

    return HL20TrimResult(
        mach=float(mach),
        alt_m=h_star,
        tas_m_s=tas_star,
        qbar_pa=qbar_star,
        alpha_deg=a_star,
        gamma_deg=gamma_star,
        de_deg=de_star,
        dbfu_deg=dbfu_star,
        dbfl_deg=dbfl_deg,
        controls_deg=ctrl_star,
        CL=float(c_star[0]),
        CD=float(c_star[1]),
        CM_cm=float(cm_cm_star),
        L_over_D=lod,
        normal_load_g=nz_g,
        qdot_rad_s2=qdot,
        residual_norm=float(np.linalg.norm(sol.fun)),
        x0=x0,
    )
