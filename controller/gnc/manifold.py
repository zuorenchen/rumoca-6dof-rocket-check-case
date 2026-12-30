"""SO(3) / manifold operators and shared GNC command types."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Literal

import casadi as ca
import numpy as np

NavFilterKind = Literal["mekf", "ukf"]


class GNCPhase(IntEnum):
    S1_BURN = 0
    COAST = 1
    S2_BURN = 2
    ORBIT = 3


@dataclass
class TVCCommand:
    """Flight-computer output command sent to the TVC actuator and staging logic."""

    stage1_cmd: float
    stage2_cmd: float
    staged_cmd: float
    delta_cmd_rad: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    phase: GNCPhase = GNCPhase.S1_BURN
    u_thrust_eci: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0], dtype=np.float64))
    psi_gems_rad: float = 0.0


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of scalar-first quaternions [w, x, y, z]."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_norm(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-15:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    inv = -1.0 / n if w < 0.0 else 1.0 / n
    return np.array([w * inv, x * inv, y * inv, z * inv], dtype=np.float64)


def so3_exp(theta: np.ndarray) -> np.ndarray:
    """Rotation vector ``theta`` [rad] -> unit quaternion [w, x, y, z]."""
    tx, ty, tz = float(theta[0]), float(theta[1]), float(theta[2])
    ang = math.sqrt(tx * tx + ty * ty + tz * tz)
    if ang < 1e-10:
        hx, hy, hz = 0.5 * tx, 0.5 * ty, 0.5 * tz
        n = math.sqrt(1.0 + hx * hx + hy * hy + hz * hz)
        return np.array([1.0 / n, hx / n, hy / n, hz / n], dtype=np.float64)
    half_ang = 0.5 * ang
    s = math.sin(half_ang) / ang
    return np.array([math.cos(half_ang), tx * s, ty * s, tz * s], dtype=np.float64)


def so3_log(q: np.ndarray) -> np.ndarray:
    """Unit quaternion [w, x, y, z] -> shortest-path rotation vector [rad]."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-15:
        return np.zeros(3, dtype=np.float64)
    inv = -1.0 / n if w < 0.0 else 1.0 / n
    qw, qx, qy, qz = w * inv, x * inv, y * inv, z * inv
    vnorm = math.sqrt(qx * qx + qy * qy + qz * qz)
    if vnorm < 1e-12:
        return np.array([2.0 * qx, 2.0 * qy, 2.0 * qz], dtype=np.float64)
    scale = 2.0 * math.atan2(vnorm, qw) / vnorm
    return np.array([qx * scale, qy * scale, qz * scale], dtype=np.float64)


def boxplus(x: np.ndarray, dx: np.ndarray) -> np.ndarray:
    """Retraction on R^3 x R^3 x SO(3) x R^6: 16-state nominal + 15-state error."""
    out = np.empty(16, dtype=np.float64)
    out[0:6] = x[0:6] + dx[0:6]
    dq = so3_exp(dx[6:9])
    w1, x1, y1, z1 = float(x[6]), float(x[7]), float(x[8]), float(x[9])
    w2, x2, y2, z2 = float(dq[0]), float(dq[1]), float(dq[2]), float(dq[3])
    qw = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    qx = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    qy = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    qz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    inv = -1.0 / n if qw < 0.0 else 1.0 / n
    out[6], out[7], out[8], out[9] = qw * inv, qx * inv, qy * inv, qz * inv
    out[10:16] = x[10:16] + dx[9:15]
    return out


def boxminus(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Inverse retraction on R^3 x R^3 x SO(3) x R^6: 16-state diff -> 15-state error."""
    out = np.empty(15, dtype=np.float64)
    out[0:6] = x1[0:6] - x2[0:6]
    w1, x_1, y_1, z_1 = float(x2[6]), -float(x2[7]), -float(x2[8]), -float(x2[9])
    w2, x_2, y_2, z_2 = float(x1[6]), float(x1[7]), float(x1[8]), float(x1[9])
    qw = w1 * w2 - x_1 * x_2 - y_1 * y_2 - z_1 * z_2
    qx = w1 * x_2 + x_1 * w2 + y_1 * z_2 - z_1 * y_2
    qy = w1 * y_2 - x_1 * z_2 + y_1 * w2 + z_1 * x_2
    qz = w1 * z_2 + x_1 * y_2 - y_1 * x_2 + z_1 * w2
    if qw < 0.0:
        qw, qx, qy, qz = -qw, -qx, -qy, -qz
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n > 1e-15:
        inv = 1.0 / n
        qw, qx, qy, qz = qw * inv, qx * inv, qy * inv, qz * inv
    vnorm = math.sqrt(qx * qx + qy * qy + qz * qz)
    if vnorm < 1e-12:
        out[6], out[7], out[8] = 2.0 * qx, 2.0 * qy, 2.0 * qz
    else:
        scale = 2.0 * math.atan2(vnorm, qw) / vnorm
        out[6], out[7], out[8] = qx * scale, qy * scale, qz * scale
    out[9:15] = x1[10:16] - x2[10:16]
    return out


def ca_quat_mul(q1: ca.MX, q2: ca.MX) -> ca.MX:
    w1, x1, y1, z1 = q1[0], q1[1], q1[2], q1[3]
    w2, x2, y2, z2 = q2[0], q2[1], q2[2], q2[3]
    return ca.vertcat(
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def ca_boxplus(x: ca.MX, dx: ca.MX) -> ca.MX:
    """Differentiable CasADi retraction exact to 2nd order around dx = 0."""
    th = dx[6:9]
    th2 = ca.dot(th, th)
    # Taylor expansion around 0 avoids 0/0 NaN in CasADi AD Jacobian evaluation
    w = 1.0 - th2 / 8.0
    s = 0.5 - th2 / 48.0
    dq = ca.vertcat(w, th[0] * s, th[1] * s, th[2] * s)
    qn = ca_quat_mul(x[6:10], dq)
    qn = qn / ca.sqrt(ca.dot(qn, qn) + 1e-30)
    return ca.vertcat(x[0:6] + dx[0:6], qn, x[10:16] + dx[9:15])


def ca_boxminus(x1: ca.MX, x2: ca.MX) -> ca.MX:
    """Differentiable CasADi inverse retraction exact around x1 = x2."""
    q2_conj = ca.vertcat(x2[6], -x2[7], -x2[8], -x2[9])
    dq = ca_quat_mul(q2_conj, x1[6:10])
    sgn = ca.if_else(dq[0] < 0.0, -1.0, 1.0)
    qw = sgn * dq[0]
    qv = sgn * dq[1:4]
    # 2 * atan2(|qv|, qw) / |qv| * qv -> smooth 2 * qv / qw near identity
    dtheta = (2.0 / (qw + 1e-30)) * qv
    return ca.vertcat(x1[0:6] - x2[0:6], dtheta, x1[10:16] - x2[10:16])
