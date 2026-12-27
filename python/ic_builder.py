"""Convert NESC geodetic/NED/Euler/ECEF-rate initial conditions to ECI SI state."""

from __future__ import annotations

import math
import numpy as np

RE_WGS84 = 6378137.0
INV_F = 298.257223563
F_WGS84 = 1.0 / INV_F
E2 = F_WGS84 * (2.0 - F_WGS84)
OMEGA_E = 7.292115e-5
R_SPHERE = 6371007.1809
FT2M = 0.3048
LBF2N = 4.4482216152605
SLUG2KG = LBF2N / FT2M


def lla_to_ecef(lat_rad: float, lon_rad: float, alt_m: float, spherical_earth: bool = False) -> np.ndarray:
    sp, cp = math.sin(lat_rad), math.cos(lat_rad)
    sl, cl = math.sin(lon_rad), math.cos(lon_rad)
    if spherical_earth:
        r = R_SPHERE + alt_m
        return np.array([r * cp * cl, r * cp * sl, r * sp], dtype=np.float64)
    n = RE_WGS84 / math.sqrt(1.0 - E2 * sp * sp)
    return np.array(
        [
            (n + alt_m) * cp * cl,
            (n + alt_m) * cp * sl,
            (n * (1.0 - E2) + alt_m) * sp,
        ],
        dtype=np.float64,
    )


def ned_to_eci_dcm(lat_rad: float, lon_inertial_rad: float) -> np.ndarray:
    sp, cp = math.sin(lat_rad), math.cos(lat_rad)
    sl, cl = math.sin(lon_inertial_rad), math.cos(lon_inertial_rad)
    return np.array(
        [
            [-sp * cl, -sl, -cp * cl],
            [-sp * sl, cl, -cp * sl],
            [cp, 0.0, -sp],
        ],
        dtype=np.float64,
    )


def euler321_to_dcm(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
    """Return C_nb (body -> NED) for Z-Y-X (yaw-pitch-roll) rotation."""
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def dcm_to_quat(C: np.ndarray) -> np.ndarray:
    """Return scalar-first unit quaternion [w, x, y, z] matching C."""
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
    q /= np.linalg.norm(q)
    return q


def build_eci_ic(
    lat_deg: float,
    lon_deg: float,
    alt_ft: float,
    v_ned_ft_s: tuple[float, float, float],
    rpy_deg: tuple[float, float, float],
    omega_b_wrt_ecef_deg_s: tuple[float, float, float],
    spherical_earth: bool = False,
    rotating_earth: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build SI ECI initial state (r_eci, v_eci, q_ib, omega_b_wrt_eci) at t = 0."""
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    alt_m = alt_ft * FT2M
    omega = OMEGA_E if rotating_earth else 0.0

    r_eci = lla_to_ecef(lat, lon, alt_m, spherical_earth=spherical_earth)
    C_in = ned_to_eci_dcm(lat, lon)
    v_ned_m_s = np.array(v_ned_ft_s, dtype=np.float64) * FT2M
    v_rel_eci = C_in @ v_ned_m_s
    v_eci = v_rel_eci + np.cross(np.array([0.0, 0.0, omega]), r_eci)

    C_nb = euler321_to_dcm(
        math.radians(rpy_deg[0]),
        math.radians(rpy_deg[1]),
        math.radians(rpy_deg[2]),
    )
    C_ib = C_in @ C_nb
    q_ib = dcm_to_quat(C_ib)

    # NESC IC table body rates are relative to Earth-fixed frame (no transport rate).
    omega_e_b = C_ib.T @ np.array([0.0, 0.0, omega])
    omega_b = np.radians(np.array(omega_b_wrt_ecef_deg_s, dtype=np.float64)) + omega_e_b
    return r_eci, v_eci, q_ib, omega_b
