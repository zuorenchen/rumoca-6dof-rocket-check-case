"""Gain-scheduled, moment-normalized 2-axis TVC pointing controller."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from controller.gnc.specs import inertia_yy_kgm2, nozzle_lever_arm_m


@dataclass(frozen=True)
class TVCControlGains:
    kp_rad_s: float = 1.8
    kd_rad_s: float = 5.0
    max_slew_deg_s: float = 50.0
    max_gimbal_deg: float = 15.0


class TVCAttitudeController:
    """Moment-normalized cascaded 2-axis TVC pointing controller."""

    def __init__(self, gains: TVCControlGains | None = None) -> None:
        self.gains = TVCControlGains() if gains is None else gains
        self._max_slew_rad_s = math.radians(self.gains.max_slew_deg_s)
        self._max_gimbal_rad = math.radians(self.gains.max_gimbal_deg)
        self._zero2 = np.zeros(2, dtype=np.float64)

    def compute(
        self,
        q_hat: np.ndarray,
        omega_hat_b: np.ndarray,
        u_thrust_eci: np.ndarray,
        mass_kg: float,
        staged: bool,
        thrust_n: float,
        rate_null_only: bool = False,
    ) -> np.ndarray:
        if thrust_n <= 0.0:
            return self._zero2.copy()

        g = self.gains
        if rate_null_only:
            wy_cmd = 0.0
            wz_cmd = 0.0
        else:
            w, x, y, z = float(q_hat[0]), float(q_hat[1]), float(q_hat[2]), float(q_hat[3])
            ux, uy, uz = float(u_thrust_eci[0]), float(u_thrust_eci[1]), float(u_thrust_eci[2])
            # u_b = C_ib^T @ u_thrust_eci (scalarized; avoids 3x3 DCM allocation)
            ubx = (1.0 - 2.0 * (y * y + z * z)) * ux + 2.0 * (x * y + w * z) * uy + 2.0 * (x * z - w * y) * uz
            uby = 2.0 * (x * y - w * z) * ux + (1.0 - 2.0 * (x * x + z * z)) * uy + 2.0 * (y * z + w * x) * uz
            ubz = 2.0 * (x * z + w * y) * ux + 2.0 * (y * z - w * x) * uy + (1.0 - 2.0 * (x * x + y * y)) * uz
            # Shortest-path 2-axis pitch/yaw pointing error (ignores unactuated roll)
            # +delta_y -> +M_y -> +omega_y (nose toward -Z_b); +delta_z -> +M_z -> +omega_z (nose toward +Y_b)
            e_y = math.atan2(-ubz, ubx)
            e_z = math.atan2(uby, ubx)
            w_max = self._max_slew_rad_s
            wy_raw = g.kp_rad_s * e_y
            wz_raw = g.kp_rad_s * e_z
            wy_cmd = -w_max if wy_raw < -w_max else (w_max if wy_raw > w_max else wy_raw)
            wz_cmd = -w_max if wz_raw < -w_max else (w_max if wz_raw > w_max else wz_raw)

        i_yy = inertia_yy_kgm2(mass_kg, staged)
        l_tvc = nozzle_lever_arm_m(mass_kg, staged)
        scale = (i_yy * g.kd_rad_s) / max(thrust_n * l_tvc, 1.0)
        dy = scale * (wy_cmd - float(omega_hat_b[1]))
        dz = scale * (wz_cmd - float(omega_hat_b[2]))
        lim = self._max_gimbal_rad
        mag = math.hypot(dy, dz)
        if mag > lim and mag > 0.0:
            s = lim / mag
            dy *= s
            dz *= s
        return np.array([dy, dz], dtype=np.float64)
