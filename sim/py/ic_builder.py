"""Convert NESC geodetic/NED/Euler/ECEF-rate initial conditions to ECI SI state."""

from __future__ import annotations

import math

import numpy as np

from rocket_params import (
    E2,
    F_WGS84,
    FT2M,
    INV_F,
    J2_WGS84,
    LBF2N,
    MU_WGS84,
    OMEGA_E,
    R_SPHERE,
    RE_WGS84,
    SLUG2KG,
)

__all__ = [
    "E2",
    "FT2M",
    "F_WGS84",
    "INV_F",
    "J2_WGS84",
    "LBF2N",
    "MU_WGS84",
    "OMEGA_E",
    "RE_WGS84",
    "R_SPHERE",
    "SLUG2KG",
    "build_eci_ic",
    "build_orbital_ic",
    "dcm_to_quat",
    "euler321_to_dcm",
    "lla_to_ecef",
    "lvlh_to_eci_dcm",
    "ned_to_eci_dcm",
    "quat_err_deg",
    "quat_to_dcm",
]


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


def quat_to_dcm(q: np.ndarray) -> np.ndarray:
    """Return 3x3 DCM from scalar-first unit quaternion [w, x, y, z]."""
    w, x, y, z = (float(v) for v in q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_err_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    """Geodesic angle [deg] between two scalar-first quaternions (double-cover invariant)."""
    dot = abs(float(np.dot(q1 / np.linalg.norm(q1), q2 / np.linalg.norm(q2))))
    return math.degrees(2.0 * math.acos(min(1.0, max(-1.0, dot))))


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


def lvlh_to_eci_dcm(r_eci: np.ndarray, v_eci: np.ndarray) -> np.ndarray:
    """Return C_il (LVLH -> ECI): z_l nadir (-r/|r|), y_l orbit-anti-normal (-(r x v)/|h|), x_l = y_l x z_l."""
    zl = -r_eci / np.linalg.norm(r_eci)
    h = np.cross(r_eci, v_eci)
    yl = -h / np.linalg.norm(h)
    xl = np.cross(yl, zl)
    return np.column_stack([xl, yl, zl])


def _rx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _ry(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def build_orbital_ic(
    r_eci0: tuple[float, float, float] | np.ndarray,
    v_eci0: tuple[float, float, float] | np.ndarray,
    lvlh_euler_deg: tuple[float, float, float],
    rate_mode: str = "zero_lvlh",
    euler_order: str = "321",
    extra_lvlh_rate_deg_s: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build SI J2000 ECI initial state (r0, v0, q_ib0, omega_b0_wrt_eci) for NESC orbital scenarios."""
    r0 = np.asarray(r_eci0, dtype=np.float64)
    v0 = np.asarray(v_eci0, dtype=np.float64)
    roll, pitch, yaw = (math.radians(a) for a in lvlh_euler_deg)
    if euler_order == "321":
        C_lb = euler321_to_dcm(roll, pitch, yaw)
    elif euler_order == "231":
        # Intrinsic pitch (Y) then yaw (Z) then roll (X) -> Orbit 10A-D
        C_lb = _ry(pitch) @ _rz(yaw) @ _rx(roll)
    else:
        raise ValueError(f"Unsupported euler_order={euler_order!r}")
    C_il = lvlh_to_eci_dcm(r0, v0)
    C_ib = C_il @ C_lb
    q_ib = dcm_to_quat(C_ib)
    if rate_mode == "zero_inertial":
        omega_b = np.zeros(3, dtype=np.float64)
    elif rate_mode == "zero_lvlh":
        h_norm = float(np.linalg.norm(np.cross(r0, v0)))
        r_norm2 = float(np.dot(r0, r0))
        omega_lvlh_in_l = np.array([0.0, -h_norm / r_norm2, 0.0], dtype=np.float64)
        omega_b = C_lb.T @ omega_lvlh_in_l + np.radians(np.asarray(extra_lvlh_rate_deg_s, dtype=np.float64))
    else:
        raise ValueError(f"Unsupported rate_mode={rate_mode!r}")
    return r0, v0, q_ib, omega_b
