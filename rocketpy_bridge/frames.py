"""RocketPy coordinate-frame transforms and fast Bowring vertical-velocity helper."""

from __future__ import annotations

import math

import numpy as np

from ._common import E2, OMEGA_E, RE_WGS84, WGS84_B, WGS84_EP2

# Coordinate frame transforms:
# B_rp (+z_rp nose, +x_rp, +y_rp) -> B_aero (+x_b nose, +y_b, +z_b)
P_RP_TO_AERO = np.array(
    [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
    dtype=np.float64,
)
# ENU -> NED
T_NED_ENU = np.array(
    [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
    dtype=np.float64,
)


def euler313_to_dcm(phi_rad: float, theta_rad: float, psi_rad: float) -> np.ndarray:
    """Return ENU <- B_rp DCM for RocketPy's intrinsic 3-1-3 (psi, theta, phi) convention.

    Matches `Matrix.transformation(euler313_to_quaternions(phi, theta, psi))` in RocketPy.
    """
    c_psi, s_psi = math.cos(psi_rad), math.sin(psi_rad)
    c_th, s_th = math.cos(theta_rad), math.sin(theta_rad)
    c_phi, s_phi = math.cos(phi_rad), math.sin(phi_rad)
    rz_psi = np.array([[c_psi, -s_psi, 0.0], [s_psi, c_psi, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rx_th = np.array([[1.0, 0.0, 0.0], [0.0, c_th, -s_th], [0.0, s_th, c_th]], dtype=np.float64)
    rz_phi = np.array([[c_phi, -s_phi, 0.0], [s_phi, c_phi, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz_psi @ rx_th @ rz_phi


def launch_attitude_c_nb(inclination_deg: float, heading_deg: float, rail_button_phi_rad: float = 0.0) -> np.ndarray:
    """Return C_nb (B_aero -> NED) for RocketPy launch `(inclination, heading)`."""
    psi = math.radians(-heading_deg)
    theta = math.radians(inclination_deg - 90.0)
    K_enu_rp = euler313_to_dcm(rail_button_phi_rad, theta, psi)
    return T_NED_ENU @ K_enu_rp @ P_RP_TO_AERO


def quat_to_dcm(q: np.ndarray) -> np.ndarray:
    """Return DCM from scalar-first unit quaternion `[w, x, y, z]`."""
    qn = q / np.linalg.norm(q)
    w, x, y, z = qn
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def eval_v_up_fast(t: float, x: np.ndarray, spherical_earth: bool = False) -> float:
    """Analytical Bowring ECI->geodetic vertical velocity `v_up = -v_d` matching C99 runner."""
    rx, ry, rz = float(x[0]), float(x[1]), float(x[2])
    vx, vy, vz = float(x[3]), float(x[4]), float(x[5])
    th = OMEGA_E * t
    c, s = math.cos(th), math.sin(th)
    xe = c * rx + s * ry
    ye = -s * rx + c * ry
    ze = rz
    p = math.hypot(xe, ye)
    lon = math.atan2(ye, xe)
    if spherical_earth:
        lat = math.atan2(ze, p)
    else:
        psi = math.atan2(ze * RE_WGS84, p * WGS84_B)
        sp, cp = math.sin(psi), math.cos(psi)
        lat = math.atan2(
            ze + WGS84_EP2 * WGS84_B * sp * sp * sp,
            p - E2 * RE_WGS84 * cp * cp * cp,
        )
    lam = lon + th
    clat, slat = math.cos(lat), math.sin(lat)
    clam, slam = math.cos(lam), math.sin(lam)
    vrx = vx + OMEGA_E * ry
    vry = vy - OMEGA_E * rx
    vrz = vz
    return clat * clam * vrx + clat * slam * vry + slat * vrz
