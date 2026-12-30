"""Gain-scheduled, moment-normalized 2-axis TVC pointing controller."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from controller.gnc.specs import inertia_yy_kgm2, nozzle_lever_arm_m, quat_to_dcm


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
            return np.zeros(2, dtype=np.float64)

        g = self.gains
        if rate_null_only:
            omega_cmd = np.zeros(2, dtype=np.float64)
        else:
            c_ib = quat_to_dcm(q_hat)
            u_b = c_ib.T @ u_thrust_eci
            # Shortest-path 2-axis pitch/yaw pointing error (ignores unactuated roll)
            # +delta_y -> +M_y -> +omega_y (nose toward -Z_b); +delta_z -> +M_z -> +omega_z (nose toward +Y_b)
            e_y = math.atan2(-float(u_b[2]), float(u_b[0]))
            e_z = math.atan2(float(u_b[1]), float(u_b[0]))
            w_max = math.radians(g.max_slew_deg_s)
            omega_cmd = np.array(
                [
                    float(np.clip(g.kp_rad_s * e_y, -w_max, w_max)),
                    float(np.clip(g.kp_rad_s * e_z, -w_max, w_max)),
                ],
                dtype=np.float64,
            )

        w_err = omega_cmd - omega_hat_b[1:3]
        i_yy = inertia_yy_kgm2(mass_kg, staged)
        l_tvc = nozzle_lever_arm_m(mass_kg, staged)
        tau_cmd = i_yy * g.kd_rad_s * w_err
        delta = tau_cmd / max(thrust_n * l_tvc, 1.0)
        lim = math.radians(g.max_gimbal_deg)
        mag = float(np.linalg.norm(delta))
        if mag > lim and mag > 0.0:
            delta *= lim / mag
        return delta
