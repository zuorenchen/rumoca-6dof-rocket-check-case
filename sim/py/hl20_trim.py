"""6-DoF numerical trim solver and initial-state builder for NASA HL-20 on `unified_hl20`."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from sim.py.hl20_aero import HL20AeroModel, HL20VehicleParams, load_hl20_params
from sim.py.plant_wrapper import CPlant

LAT0_RAD = math.radians(28.5728722)  # KSC / Cape Canaveral nominal latitude
LON0_RAD = math.radians(-80.6489808)
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def _dcm_ned_to_eci(lat_rad: float, lon_rad: float) -> np.ndarray:
    sl, cl = math.sin(lat_rad), math.cos(lat_rad)
    so, co = math.sin(lon_rad), math.cos(lon_rad)
    return np.array(
        [
            [-sl * co, -so, -cl * co],
            [-sl * so, co, -cl * so],
            [cl, 0.0, -sl],
        ],
        dtype=np.float64,
    )


def _euler321_to_dcm(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    # C_nb: body -> NED
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _dcm_to_quat_wxyz(C: np.ndarray) -> np.ndarray:
    tr = float(np.trace(C))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (C[2, 1] - C[1, 2]) / s, (C[0, 2] - C[2, 0]) / s, (C[1, 0] - C[0, 1]) / s])
    elif C[0, 0] > C[1, 1] and C[0, 0] > C[2, 2]:
        s = math.sqrt(1.0 + C[0, 0] - C[1, 1] - C[2, 2]) * 2.0
        q = np.array([(C[2, 1] - C[1, 2]) / s, 0.25 * s, (C[0, 1] + C[1, 0]) / s, (C[0, 2] + C[2, 0]) / s])
    elif C[1, 1] > C[2, 2]:
        s = math.sqrt(1.0 + C[1, 1] - C[0, 0] - C[2, 2]) * 2.0
        q = np.array([(C[0, 2] - C[2, 0]) / s, (C[0, 1] + C[1, 0]) / s, 0.25 * s, (C[1, 2] + C[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + C[2, 2] - C[0, 0] - C[1, 1]) * 2.0
        q = np.array([(C[1, 0] - C[0, 1]) / s, (C[0, 2] + C[2, 0]) / s, (C[1, 2] + C[2, 1]) / s, 0.25 * s])
    if q[0] < 0.0:
        q = -q
    return q / np.linalg.norm(q)


def _lla_to_ecef(lat_rad: float, lon_rad: float, alt_m: float) -> np.ndarray:
    sl, cl = math.sin(lat_rad), math.cos(lat_rad)
    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sl * sl)
    return np.array(
        [(n + alt_m) * cl * math.cos(lon_rad), (n + alt_m) * cl * math.sin(lon_rad), (n * (1.0 - WGS84_E2) + alt_m) * sl],
        dtype=np.float64,
    )


def us76_speed_of_sound(alt_m: float) -> float:
    """Fast piecewise US76 sound speed [m/s] up to 84 km (matches RocketModel US76)."""
    R_e = 6356766.0
    h = R_e * alt_m / (R_e + alt_m)
    layers = [
        (0.0, 288.15, -0.0065),
        (11000.0, 216.65, 0.0),
        (20000.0, 216.65, 0.001),
        (32000.0, 228.65, 0.0028),
        (47000.0, 270.65, 0.0),
        (51000.0, 270.65, -0.0028),
        (71000.0, 214.65, -0.002),
    ]
    T = layers[-1][1] + layers[-1][2] * (min(h, 84852.0) - layers[-1][0])
    for i in range(len(layers) - 1):
        h0, T0, L = layers[i]
        h1 = layers[i + 1][0]
        if h <= h1:
            T = T0 + L * (max(h, 0.0) - h0)
            break
    return math.sqrt(1.4 * 287.05287 * T)


def us76_density(alt_m: float) -> float:
    """Fast piecewise US76 density [kg/m^3] up to 84 km (matches RocketModel US76)."""
    R_e = 6356766.0
    g0 = 9.80665
    R_air = 287.05287
    h = max(0.0, min(84852.0, R_e * alt_m / (R_e + alt_m)))
    layers = [
        (0.0, 288.15, -0.0065),
        (11000.0, 216.65, 0.0),
        (20000.0, 216.65, 0.001),
        (32000.0, 228.65, 0.0028),
        (47000.0, 270.65, 0.0),
        (51000.0, 270.65, -0.0028),
        (71000.0, 214.65, -0.002),
        (84852.0, 186.946, 0.0),
    ]
    P = 101325.0
    T = 288.15
    for i in range(len(layers) - 1):
        h0, T0, L = layers[i]
        h1 = layers[i + 1][0]
        dh = min(h, h1) - h0
        if abs(L) < 1e-12:
            T = T0
            P *= math.exp(-g0 * dh / (R_air * T0))
        else:
            T = T0 + L * dh
            P *= (T / T0) ** (-g0 / (R_air * L))
        if h <= h1:
            break
    return P / (R_air * T)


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
            "F_ctrl_bx": 0.0,
            "F_ctrl_by": 0.0,
            "F_ctrl_bz": 0.0,
            "M_ctrl_bx": 0.0,
            "M_ctrl_by": 0.0,
            "M_ctrl_bz": 0.0,
            "CL_hl20_in": 0.0,
            "CD_hl20_in": 0.0,
            "CY_hl20_in": 0.0,
            "CR_hl20_in": 0.0,
            "CM_hl20_in": 0.0,
            "CN_hl20_in": 0.0,
        }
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

    r_eci = _lla_to_ecef(lat_rad, lon_rad, alt_m)
    C_in = _dcm_ned_to_eci(lat_rad, lon_rad)
    C_nb = _euler321_to_dcm(0.0, pitch_r, hdg_r)
    C_ib = C_in @ C_nb

    v_ned = tas_m_s * np.array(
        [math.cos(gamma_r) * math.cos(hdg_r), math.cos(gamma_r) * math.sin(hdg_r), -math.sin(gamma_r)],
        dtype=np.float64,
    )
    omega_vec = np.array([0.0, 0.0, earth_omega], dtype=np.float64)
    v_eci = C_in @ v_ned + np.cross(omega_vec, r_eci)
    q_ib = _dcm_to_quat_wxyz(C_ib)
    return np.concatenate([r_eci, v_eci, q_ib, np.zeros(3, dtype=np.float64)])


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
    g_std = 9.80665
    p_vec = make_hl20_plant_params(plant, p_veh, earth_omega=earth_omega)
    slot_cl = plant.p_slot("CL_hl20_in")

    def _cm_about_cm(a_deg: float, de_deg: float, h_m: float, dbu_d: float = dbfu_deg) -> tuple[np.ndarray, float, float]:
        tas = mach * us76_speed_of_sound(h_m)
        ctrl = np.array([dbu_d, dbu_d, dbfl_deg, dbfl_deg, de_deg, de_deg, 0.0, 0.0])
        c = aero.eval_si(a_deg, 0.0, mach, (0.0, 0.0, 0.0), tas, h_m, ctrl).copy()
        a_r = math.radians(a_deg)
        cz = -c[0] * math.cos(a_r) - c[1] * math.sin(a_r)
        cm_cm = c[4] + (p_veh.dxcg_fwd_m / p_veh.c_bar_m) * cz
        return c, tas, cm_cm

    def _unpack_pitch(p_cmd: float) -> tuple[float, float]:
        # p_cmd in [-90, 30]: [-30, 30] -> wing flaps; below -30 -> upper body flaps assist TEU (TM-107580 p. 16)
        if p_cmd >= -30.0:
            return p_cmd, dbfu_deg
        return -30.0, max(-60.0, dbfu_deg + (p_cmd + 30.0))

    if alt_m is not None:
        h_fix = float(alt_m)
        a_init = 8.0 if alpha_deg is None else float(alpha_deg)

        def res_alt(u: np.ndarray) -> np.ndarray:
            a_d = float(u[0])
            de_d, dbu_d = _unpack_pitch(float(u[1]))
            c, tas, cm_cm = _cm_about_cm(a_d, de_d, h_fix, dbu_d)
            qbar = 0.5 * us76_density(h_fix) * tas * tas
            g_eq = math.atan2(-c[1], max(c[0], 1e-4)) if gamma_deg is None else math.radians(gamma_deg)
            lift_err = (qbar * p_veh.S_ref_m2 * c[0] - p_veh.mass_kg * g_std * math.cos(g_eq)) / (p_veh.mass_kg * g_std)
            return np.array([lift_err, cm_cm * 10.0], dtype=np.float64)

        sol = least_squares(res_alt, x0=[a_init, 0.0], bounds=([-2.0, -90.0], [20.0, 30.0]), xtol=1e-11, ftol=1e-11)
        a_star = float(sol.x[0])
        de_star, dbfu_star = _unpack_pitch(float(sol.x[1]))
        h_star = h_fix
    elif alpha_deg is not None:
        a_fix = float(alpha_deg)
        h_guess = 10000.0 if mach < 1.2 else (20000.0 if mach < 3.0 else 30000.0)

        def res_alpha(u: np.ndarray) -> np.ndarray:
            h_m = float(u[0])
            de_d, dbu_d = _unpack_pitch(float(u[1]))
            c, tas, cm_cm = _cm_about_cm(a_fix, de_d, h_m, dbu_d)
            qbar = 0.5 * us76_density(h_m) * tas * tas
            g_eq = math.atan2(-c[1], max(c[0], 1e-4)) if gamma_deg is None else math.radians(gamma_deg)
            lift_err = (qbar * p_veh.S_ref_m2 * c[0] - p_veh.mass_kg * g_std * math.cos(g_eq)) / (p_veh.mass_kg * g_std)
            return np.array([lift_err, cm_cm * 10.0], dtype=np.float64)

        sol = least_squares(res_alpha, x0=[h_guess, 0.0], bounds=([500.0, -90.0], [32500.0, 30.0]), xtol=1e-11, ftol=1e-11)
        h_star = float(sol.x[0])
        de_star, dbfu_star = _unpack_pitch(float(sol.x[1]))
        a_star = a_fix
    else:
        raise ValueError("Provide either alt_m or alpha_deg to solve_hl20_trim")

    ctrl_star = np.array([dbfu_star, dbfu_star, dbfl_deg, dbfl_deg, de_star, de_star, 0.0, 0.0], dtype=np.float64)
    c_star, tas_star, cm_cm_star = _cm_about_cm(a_star, de_star, h_star, dbfu_star)
    gamma_star = math.degrees(math.atan2(-c_star[1], max(c_star[0], 1e-6))) if gamma_deg is None else float(gamma_deg)
    qbar_star = 0.5 * us76_density(h_star) * tas_star * tas_star
    x0 = build_hl20_state(h_star, tas_star, a_star, gamma_star, earth_omega=earth_omega)

    # Verify exact angular acceleration on compiled `unified_hl20` plant
    p_vec[slot_cl : slot_cl + 6] = c_star
    dx0 = plant.rhs(0.0, x0, p_vec)
    qdot = float(dx0[11])
    lod = float(c_star[0] / max(c_star[1], 1e-9))
    nz_g = float(qbar_star * p_veh.S_ref_m2 * c_star[0] / (p_veh.mass_kg * g_std * max(math.cos(math.radians(gamma_star)), 1e-3)))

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
