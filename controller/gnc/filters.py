"""IMU-origin strapdown INS navigation filters (ErrorStateMEKF and ManifoldUKF)."""

from __future__ import annotations

import math

import numpy as np

from controller.gnc.ins_backend import RumocaINSBackend
from controller.gnc.manifold import boxplus, quat_mul, quat_norm, so3_exp
from controller.gnc.specs import (
    LN200S_SPEC,
    TR2S_LEO_LV_SPEC,
    GPSReading,
    GPSSpec,
    IMUReading,
    IMUSpec,
    quat_to_dcm,
    sensor_lever_arm_b,
)


def _ensure_psd(P: np.ndarray, min_eig: float = 1e-18) -> np.ndarray:
    Ps = 0.5 * (P + P.T)
    try:
        np.linalg.cholesky(Ps)
        return Ps
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(Ps)
        vals = np.maximum(vals, min_eig)
        return 0.5 * ((vecs * vals) @ vecs.T + ((vecs * vals) @ vecs.T).T)


def _build_ins_covariances(
    imu_spec: IMUSpec,
    gps_spec: GPSSpec,
    dt_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build ``(P0, Q_u_cont_scaled, Q_b_density, R_gps)`` from LN-200S and TR-2S specs."""
    p0_diag = np.array(
        [
            2.0**2, 2.0**2, 2.0**2,  # r_imu [m^2]
            0.2**2, 0.2**2, 0.2**2,  # v_imu [(m/s)^2]
            math.radians(0.25) ** 2, math.radians(0.25) ** 2, math.radians(0.25) ** 2,  # att [rad^2]
            (2.0 * imu_spec.gyro_bias_repeat_rad_s) ** 2,
            (2.0 * imu_spec.gyro_bias_repeat_rad_s) ** 2,
            (2.0 * imu_spec.gyro_bias_repeat_rad_s) ** 2,
            (2.0 * imu_spec.accel_bias_repeat_mps2) ** 2,
            (2.0 * imu_spec.accel_bias_repeat_mps2) ** 2,
            (2.0 * imu_spec.accel_bias_repeat_mps2) ** 2,
        ],
        dtype=np.float64,
    )
    # Discrete-equivalent IMU input noise variance over step dt_s (scaled by fs = 1/dt_s)
    # Include modest conservatism for unmodeled scale-factor/vibration error (~3x white floor)
    fs = 1.0 / max(dt_s, 1e-6)
    sig_a = 3.0 * imu_spec.accel_vrw_mps2_sqrthz * math.sqrt(fs)
    sig_g = 3.0 * imu_spec.gyro_arw_rad_s_sqrthz * math.sqrt(fs)
    q_u = np.diag([sig_a**2, sig_a**2, sig_a**2, sig_g**2, sig_g**2, sig_g**2])

    # Bias random-walk / Gauss-Markov process noise density
    q_bg = 2.0 * (imu_spec.gyro_bias_instab_rad_s**2) / imu_spec.gyro_bias_tau_s
    q_ba = 2.0 * (imu_spec.accel_bias_instab_mps2**2) / imu_spec.accel_bias_tau_s
    q_b = np.zeros((15, 15), dtype=np.float64)
    q_b[9, 9] = q_b[10, 10] = q_b[11, 11] = q_bg
    q_b[12, 12] = q_b[13, 13] = q_b[14, 14] = q_ba

    # GPS measurement noise covariance inflated for unmodeled time-correlated bias
    # (tau = 60 s at 5 Hz -> effective sample correlation requires inflating R_pos)
    corr_factor = max(1.0, gps_spec.pos_bias_tau_s * gps_spec.rate_hz / 4.0)
    r_pos_var = gps_spec.pos_noise_m**2 + (gps_spec.pos_bias_sigma_m**2) * corr_factor
    r_vel_var = (2.0 * gps_spec.vel_noise_mps) ** 2
    r_gps = np.diag([r_pos_var, r_pos_var, r_pos_var, r_vel_var, r_vel_var, r_vel_var])
    return np.diag(p0_diag), q_u, q_b, r_gps


class _BaseINSFilter:
    """Common IMU-origin 16-state nominal / 15-state error covariance interface."""

    def __init__(
        self,
        backend: RumocaINSBackend,
        x0_imu: np.ndarray,
        imu_spec: IMUSpec = LN200S_SPEC,
        gps_spec: GPSSpec = TR2S_LEO_LV_SPEC,
        dt_nom_s: float = 0.005,
        P0: np.ndarray | None = None,
    ) -> None:
        self.backend = backend
        self.imu_spec = imu_spec
        self.gps_spec = gps_spec
        self.x = np.asarray(x0_imu, dtype=np.float64).copy()
        self.x[6:10] = quat_norm(self.x[6:10])
        # Fixed structural lever arm: r_gps/imu = r_gps/cm - r_imu/cm
        self.r_gps_wrt_imu_b = np.array(
            [
                imu_spec.pos_vrs_m[0] - gps_spec.pos_vrs_m[0],
                gps_spec.pos_vrs_m[1] - imu_spec.pos_vrs_m[1],
                gps_spec.pos_vrs_m[2] - imu_spec.pos_vrs_m[2],
            ],
            dtype=np.float64,
        )
        self.p_base = backend.make_params(
            self.r_gps_wrt_imu_b,
            tau_bg_s=imu_spec.gyro_bias_tau_s,
            tau_ba_s=imu_spec.accel_bias_tau_s,
        )
        p0_def, self._q_u_ref, self._q_b_dens, self.R_gps = _build_ins_covariances(imu_spec, gps_spec, dt_nom_s)
        self._dt_ref = dt_nom_s
        self._accel_sf_ma_var = (imu_spec.accel_sf_ppm * 1e-6) ** 2 + (imu_spec.accel_misalign_mrad * 1e-3) ** 2
        self._gyro_sf_ma_var = (imu_spec.gyro_sf_ppm * 1e-6) ** 2 + (imu_spec.gyro_misalign_mrad * 1e-3) ** 2
        self.P = p0_def if P0 is None else np.asarray(P0, dtype=np.float64).copy()
        self._last_u = np.zeros(6, dtype=np.float64)

    def _q_u_for_dt(self, dt_s: float, u: np.ndarray | None = None) -> np.ndarray:
        if dt_s <= 0.0:
            return np.zeros((6, 6), dtype=np.float64)
        q_u = self._q_u_ref * (self._dt_ref / dt_s)
        if u is not None:
            # Underweighting for unmodeled scale-factor & misalignment during high-g / high-rate flight
            f2 = float(u[0] * u[0] + u[1] * u[1] + u[2] * u[2])
            w2 = float(u[3] * u[3] + u[4] * u[4] + u[5] * u[5])
            if f2 > 1.0:
                da = self._accel_sf_ma_var * f2 * (1.0 / max(dt_s, 1e-4))
                q_u[0, 0] += da
                q_u[1, 1] += da
                q_u[2, 2] += da
            if w2 > 1e-6:
                dg = self._gyro_sf_ma_var * w2 * (1.0 / max(dt_s, 1e-4))
                q_u[3, 3] += dg
                q_u[4, 4] += dg
                q_u[5, 5] += dg
        return q_u

    def _q_b_for_dt(self, dt_s: float) -> np.ndarray:
        return self._q_b_dens * max(dt_s, 0.0)

    @property
    def state(self) -> np.ndarray:
        return self.x.copy()

    @property
    def cov(self) -> np.ndarray:
        return self.P.copy()

    def cm_state(
        self,
        mass_kg: float,
        staged: bool,
        omega_meas_b: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Convert IMU-origin estimate to instantaneous vehicle CM frame."""
        c_ib = quat_to_dcm(self.x[6:10])
        w_raw = self._last_u[3:6] if omega_meas_b is None else omega_meas_b
        w_corr = w_raw - self.x[10:13]
        r_imu_b = sensor_lever_arm_b(self.imu_spec.pos_vrs_m, mass_kg, staged)
        wx, wy, wz = float(w_corr[0]), float(w_corr[1]), float(w_corr[2])
        rx, ry, rz = float(r_imu_b[0]), float(r_imu_b[1]), float(r_imu_b[2])
        w_x_r = np.array([wy * rz - wz * ry, wz * rx - wx * rz, wx * ry - wy * rx], dtype=np.float64)
        r_cm = self.x[0:3] - c_ib @ r_imu_b
        v_cm = self.x[3:6] - c_ib @ w_x_r
        return r_cm, v_cm, self.x[6:10].copy(), w_corr


class ErrorStateMEKF(_BaseINSFilter):
    """15-state Error-State Multiplicative EKF driven by Rumoca ODE & CasADi AD."""

    def predict(self, t_s: float, dt_s: float, imu: IMUReading) -> None:
        u = np.concatenate([imu.f_meas_b, imu.omega_meas_b])
        self._last_u = u
        phi, gam = self.backend.phi_gamma(t_s, dt_s, self.x, u, self.p_base)
        self.x = self.backend.step_rk2(t_s, dt_s, self.x, u, self.p_base)
        q_d = gam @ self._q_u_for_dt(dt_s, u) @ gam.T + self._q_b_for_dt(dt_s)
        p_new = phi @ self.P @ phi.T + q_d
        self.P = 0.5 * (p_new + p_new.T)

    def update_gps(self, t_s: float, gps: GPSReading) -> np.ndarray | None:
        if not gps.valid:
            return None
        z = np.concatenate([gps.r_gps_eci, gps.v_gps_eci])
        z_hat = self.backend.h_gps(t_s, self.x, self._last_u, self.p_base)
        innov = z - z_hat
        h_mat = self.backend.h_jac(t_s, self.x, self._last_u, self.p_base)
        s_mat = h_mat @ self.P @ h_mat.T + self.R_gps
        k_gain = np.linalg.solve(s_mat, h_mat @ self.P).T
        dx = k_gain @ innov
        self.x = boxplus(self.x, dx)
        i_kh = np.eye(15, dtype=np.float64) - k_gain @ h_mat
        # Joseph-form covariance update guarantees symmetry and PSD stability
        self.P = _ensure_psd(i_kh @ self.P @ i_kh.T + k_gain @ self.R_gps @ k_gain.T)
        return innov


class ManifoldUKF(_BaseINSFilter):
    """15-state Manifold Unscented Kalman Filter (USQUE) using Rumoca C99 ODE."""

    def __init__(
        self,
        backend: RumocaINSBackend,
        x0_imu: np.ndarray,
        imu_spec: IMUSpec = LN200S_SPEC,
        gps_spec: GPSSpec = TR2S_LEO_LV_SPEC,
        dt_nom_s: float = 0.005,
        P0: np.ndarray | None = None,
        alpha: float = 1.0,
        beta: float = 2.0,
        kappa: float = 1.0,
    ) -> None:
        super().__init__(backend, x0_imu, imu_spec, gps_spec, dt_nom_s, P0)
        n = 15
        lam = alpha * alpha * (n + kappa) - n
        self._scale = math.sqrt(n + lam)
        self._wm = np.full(2 * n + 1, 0.5 / (n + lam), dtype=np.float64)
        self._wc = np.full(2 * n + 1, 0.5 / (n + lam), dtype=np.float64)
        self._wm[0] = lam / (n + lam)
        self._wc[0] = lam / (n + lam) + (1.0 - alpha * alpha + beta)

    def _sigma_points(self) -> np.ndarray:
        ps = 0.5 * (self.P + self.P.T)
        try:
            chol = np.linalg.cholesky(ps)
        except np.linalg.LinAlgError:
            vals, vecs = np.linalg.eigh(ps)
            vals = np.maximum(vals, 1e-18)
            ps = 0.5 * ((vecs * vals) @ vecs.T + ((vecs * vals) @ vecs.T).T)
            chol = np.linalg.cholesky(ps)
        sqrt_p = chol * self._scale  # (15, 15)
        n = 15
        dx = np.zeros((2 * n + 1, n), dtype=np.float64)
        dx[1 : n + 1] = sqrt_p.T
        dx[n + 1 :] = -sqrt_p.T

        sigmas = np.empty((2 * n + 1, 16), dtype=np.float64)
        sigmas[:, 0:6] = self.x[0:6] + dx[:, 0:6]
        sigmas[:, 10:16] = self.x[10:16] + dx[:, 9:15]

        # Vectorized so3_exp + Hamilton product
        th = dx[:, 6:9]
        ang = np.linalg.norm(th, axis=1)
        half = 0.5 * ang
        small = ang < 1e-10
        s = np.where(small, 0.5, np.sin(half) / np.where(small, 1.0, ang))
        dq_w = np.where(small, 1.0, np.cos(half))
        dq_x = th[:, 0] * s
        dq_y = th[:, 1] * s
        dq_z = th[:, 2] * s
        w1, x1, y1, z1 = self.x[6], self.x[7], self.x[8], self.x[9]
        qw = w1 * dq_w - x1 * dq_x - y1 * dq_y - z1 * dq_z
        qx = w1 * dq_x + x1 * dq_w + y1 * dq_z - z1 * dq_y
        qy = w1 * dq_y - x1 * dq_z + y1 * dq_w + z1 * dq_x
        qz = w1 * dq_z + x1 * dq_y - y1 * dq_x + z1 * dq_w
        qn = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        inv = np.where(qw < 0.0, -1.0, 1.0) / np.where(qn > 1e-15, qn, 1.0)
        sigmas[:, 6] = qw * inv
        sigmas[:, 7] = qx * inv
        sigmas[:, 8] = qy * inv
        sigmas[:, 9] = qz * inv
        return sigmas

    @staticmethod
    def _so3_log_batch(qs: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
        """Compute ``so3_log(conj(q_ref) * q_i)`` for a batch ``qs`` of shape ``(N, 4)``."""
        w1, x1, y1, z1 = q_ref[0], -q_ref[1], -q_ref[2], -q_ref[3]
        w2, x2, y2, z2 = qs[:, 0], qs[:, 1], qs[:, 2], qs[:, 3]
        qw = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        qx = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        qy = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        qz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
        sgn = np.where(qw < 0.0, -1.0, 1.0)
        qw = qw * sgn
        qx = qx * sgn
        qy = qy * sgn
        qz = qz * sgn
        vnorm = np.sqrt(qx * qx + qy * qy + qz * qz)
        small = vnorm < 1e-12
        scale = np.where(small, 2.0, 2.0 * np.arctan2(vnorm, qw) / np.where(small, 1.0, vnorm))
        out = np.empty((qs.shape[0], 3), dtype=np.float64)
        out[:, 0] = qx * scale
        out[:, 1] = qy * scale
        out[:, 2] = qz * scale
        return out

    def _manifold_mean(self, sigmas: np.ndarray, x_init: np.ndarray) -> np.ndarray:
        mean = x_init.copy()
        mean[0:6] = self._wm @ sigmas[:, 0:6]
        mean[10:16] = self._wm @ sigmas[:, 10:16]
        q_mean = quat_norm(x_init[6:10])
        qs = sigmas[:, 6:10]
        for _ in range(5):
            dtheta_sum = self._wm @ self._so3_log_batch(qs, q_mean)
            q_mean = quat_norm(quat_mul(q_mean, so3_exp(dtheta_sum)))
            if float(dtheta_sum[0] ** 2 + dtheta_sum[1] ** 2 + dtheta_sum[2] ** 2) < 1e-24:
                break
        mean[6:10] = q_mean
        return mean

    def _boxminus_batch(self, sigmas: np.ndarray, x_ref: np.ndarray) -> np.ndarray:
        out = np.empty((sigmas.shape[0], 15), dtype=np.float64)
        out[:, 0:6] = sigmas[:, 0:6] - x_ref[0:6]
        out[:, 6:9] = self._so3_log_batch(sigmas[:, 6:10], x_ref[6:10])
        out[:, 9:15] = sigmas[:, 10:16] - x_ref[10:16]
        return out

    def predict(self, t_s: float, dt_s: float, imu: IMUReading) -> None:
        u = np.concatenate([imu.f_meas_b, imu.omega_meas_b])
        self._last_u = u
        sigmas = self._sigma_points()
        # Propagate all 31 sigma points directly through Rumoca C99 StrapdownINS ODE
        sigmas_next = self.backend.step_rk2_batch(t_s, dt_s, sigmas, u, self.p_base)
        x_mean = self._manifold_mean(sigmas_next, sigmas_next[0])

        dx_mat = self._boxminus_batch(sigmas_next, x_mean)
        p_pred = (dx_mat.T * self._wc) @ dx_mat

        # Add discrete input/bias process noise mapped through Rumoca AD Gamma_15
        _, gam = self.backend.phi_gamma(t_s, dt_s, x_mean, u, self.p_base)
        q_d = gam @ self._q_u_for_dt(dt_s, u) @ gam.T + self._q_b_for_dt(dt_s)
        self.x = x_mean
        self.P = _ensure_psd(p_pred + q_d)

    def update_gps(self, t_s: float, gps: GPSReading) -> np.ndarray | None:
        if not gps.valid:
            return None
        z = np.concatenate([gps.r_gps_eci, gps.v_gps_eci])
        sigmas = self._sigma_points()
        # Evaluate all 31 sigma points directly through Rumoca GPS lever-arm model
        z_sigmas = self.backend.h_gps_batch(t_s, sigmas, self._last_u, self.p_base)
        z_mean = self._wm @ z_sigmas
        dz = z_sigmas - z_mean
        dx_mat = self._boxminus_batch(sigmas, self.x)

        p_zz = (dz.T * self._wc) @ dz + self.R_gps
        p_xz = (dx_mat.T * self._wc) @ dz
        k_gain = np.linalg.solve(p_zz, p_xz.T).T
        innov = z - z_mean
        self.x = boxplus(self.x, k_gain @ innov)
        self.P = _ensure_psd(self.P - k_gain @ p_zz @ k_gain.T)
        return innov
