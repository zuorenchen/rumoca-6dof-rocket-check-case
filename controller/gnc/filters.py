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
    cm_x_vrs_m,
)


def _ensure_psd_with_chol(P: np.ndarray, min_eig: float = 1e-18) -> tuple[np.ndarray, np.ndarray]:
    Ps = 0.5 * (P + P.T)
    try:
        return Ps, np.linalg.cholesky(Ps)
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(Ps)
        vals = np.maximum(vals, min_eig)
        mat = (vecs * vals) @ vecs.T
        Ps = 0.5 * (mat + mat.T)
        return Ps, np.linalg.cholesky(Ps)


def _ensure_psd(P: np.ndarray, min_eig: float = 1e-18) -> np.ndarray:
    Ps, _ = _ensure_psd_with_chol(P, min_eig)
    return Ps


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
    fs = 1.0 / max(dt_s, 1e-6)
    sig_a = 3.0 * imu_spec.accel_vrw_mps2_sqrthz * math.sqrt(fs)
    sig_g = 3.0 * imu_spec.gyro_arw_rad_s_sqrthz * math.sqrt(fs)
    q_u = np.diag([sig_a**2, sig_a**2, sig_a**2, sig_g**2, sig_g**2, sig_g**2])

    q_bg = 2.0 * (imu_spec.gyro_bias_instab_rad_s**2) / imu_spec.gyro_bias_tau_s
    q_ba = 2.0 * (imu_spec.accel_bias_instab_mps2**2) / imu_spec.accel_bias_tau_s
    q_b = np.zeros((15, 15), dtype=np.float64)
    q_b[9, 9] = q_b[10, 10] = q_b[11, 11] = q_bg
    q_b[12, 12] = q_b[13, 13] = q_b[14, 14] = q_ba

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
        self._q_u_diag_ref = np.diag(self._q_u_ref).copy()
        self._q_b_bg_dens = float(self._q_b_dens[9, 9])
        self._q_b_ba_dens = float(self._q_b_dens[12, 12])
        self._accel_sf_ma_var = (imu_spec.accel_sf_ppm * 1e-6) ** 2 + (imu_spec.accel_misalign_mrad * 1e-3) ** 2
        self._gyro_sf_ma_var = (imu_spec.gyro_sf_ppm * 1e-6) ** 2 + (imu_spec.gyro_misalign_mrad * 1e-3) ** 2
        self.P = p0_def if P0 is None else np.asarray(P0, dtype=np.float64).copy()
        self._last_u = np.zeros(6, dtype=np.float64)
        self._q_u_diag = np.zeros(6, dtype=np.float64)
        self._gam_tmp = np.empty((15, 6), dtype=np.float64)
        self._p15_tmp = np.empty((15, 15), dtype=np.float64)
        self._p15_tmp2 = np.empty((15, 15), dtype=np.float64)
        self._x_next = np.empty(16, dtype=np.float64)

    def _fill_q_u_diag(self, dt_s: float, u: np.ndarray) -> np.ndarray:
        qd = self._q_u_diag
        if dt_s <= 0.0:
            qd[:] = 0.0
            return qd
        scale = self._dt_ref / dt_s
        ref = self._q_u_diag_ref
        qd[0] = ref[0] * scale
        qd[1] = ref[1] * scale
        qd[2] = ref[2] * scale
        qd[3] = ref[3] * scale
        qd[4] = ref[4] * scale
        qd[5] = ref[5] * scale
        f2 = float(u[0] * u[0] + u[1] * u[1] + u[2] * u[2])
        w2 = float(u[3] * u[3] + u[4] * u[4] + u[5] * u[5])
        inv_dt = 1.0 / max(dt_s, 1e-4)
        if f2 > 1.0:
            da = self._accel_sf_ma_var * f2 * inv_dt
            qd[0] += da
            qd[1] += da
            qd[2] += da
        if w2 > 1e-6:
            dg = self._gyro_sf_ma_var * w2 * inv_dt
            qd[3] += dg
            qd[4] += dg
            qd[5] += dg
        return qd

    def _q_u_for_dt(self, dt_s: float, u: np.ndarray | None = None) -> np.ndarray:
        if u is None:
            return self._q_u_ref * (self._dt_ref / dt_s) if dt_s > 0.0 else np.zeros((6, 6), dtype=np.float64)
        return np.diag(self._fill_q_u_diag(dt_s, u).copy())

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
        """Convert IMU-origin estimate to instantaneous vehicle CM frame (scalar math)."""
        xv = self.x
        w, x, y, z = float(xv[6]), float(xv[7]), float(xv[8]), float(xv[9])
        w_raw = self._last_u[3:6] if omega_meas_b is None else omega_meas_b
        wx = float(w_raw[0]) - float(xv[10])
        wy = float(w_raw[1]) - float(xv[11])
        wz = float(w_raw[2]) - float(xv[12])
        px, py, pz = self.imu_spec.pos_vrs_m
        rx = cm_x_vrs_m(mass_kg, staged) - px
        ry = py
        rz = pz
        # C_ib elements
        c00 = 1.0 - 2.0 * (y * y + z * z)
        c01 = 2.0 * (x * y - w * z)
        c02 = 2.0 * (x * z + w * y)
        c10 = 2.0 * (x * y + w * z)
        c11 = 1.0 - 2.0 * (x * x + z * z)
        c12 = 2.0 * (y * z - w * x)
        c20 = 2.0 * (x * z - w * y)
        c21 = 2.0 * (y * z + w * x)
        c22 = 1.0 - 2.0 * (x * x + y * y)
        # w x r
        vx_b = wy * rz - wz * ry
        vy_b = wz * rx - wx * rz
        vz_b = wx * ry - wy * rx
        r_cm = np.array(
            [
                float(xv[0]) - (c00 * rx + c01 * ry + c02 * rz),
                float(xv[1]) - (c10 * rx + c11 * ry + c12 * rz),
                float(xv[2]) - (c20 * rx + c21 * ry + c22 * rz),
            ],
            dtype=np.float64,
        )
        v_cm = np.array(
            [
                float(xv[3]) - (c00 * vx_b + c01 * vy_b + c02 * vz_b),
                float(xv[4]) - (c10 * vx_b + c11 * vy_b + c12 * vz_b),
                float(xv[5]) - (c20 * vx_b + c21 * vy_b + c22 * vz_b),
            ],
            dtype=np.float64,
        )
        q_hat = np.array([w, x, y, z], dtype=np.float64)
        w_corr = np.array([wx, wy, wz], dtype=np.float64)
        return r_cm, v_cm, q_hat, w_corr


class ErrorStateMEKF(_BaseINSFilter):
    """15-state Error-State Multiplicative EKF driven by Rumoca ODE & CasADi AD."""

    def predict(self, t_s: float, dt_s: float, imu: IMUReading) -> None:
        u = self._last_u
        fm = imu.f_meas_b
        wm = imu.omega_meas_b
        u[0], u[1], u[2] = fm[0], fm[1], fm[2]
        u[3], u[4], u[5] = wm[0], wm[1], wm[2]

        phi, gam = self.backend.phi_gamma_views(t_s, dt_s, self.x, u, self.p_base)
        self.backend.step_rk2_into(t_s, dt_s, self.x, u, self.p_base, self._x_next)
        self.x[:] = self._x_next

        # p_new = Phi @ P @ Phi^T + Gamma @ diag(q_u) @ Gamma^T + diag(q_b)
        np.matmul(phi, self.P, out=self._p15_tmp)
        np.matmul(self._p15_tmp, phi.T, out=self._p15_tmp2)
        qd = self._fill_q_u_diag(dt_s, u)
        np.multiply(gam, qd, out=self._gam_tmp)
        self._p15_tmp2 += self._gam_tmp @ gam.T
        if dt_s > 0.0:
            dg = self._q_b_bg_dens * dt_s
            da = self._q_b_ba_dens * dt_s
            p2 = self._p15_tmp2
            p2[9, 9] += dg
            p2[10, 10] += dg
            p2[11, 11] += dg
            p2[12, 12] += da
            p2[13, 13] += da
            p2[14, 14] += da
        np.add(self._p15_tmp2, self._p15_tmp2.T, out=self.P)
        self.P *= 0.5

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
        self._chol: np.ndarray | None = None
        self._chol_buf = np.zeros((n, n), dtype=np.float64)
        self._dx_sig = np.zeros((2 * n + 1, n), dtype=np.float64)
        self._sigmas = np.empty((2 * n + 1, 16), dtype=np.float64)
        self._dtheta_buf = np.empty((2 * n + 1, 3), dtype=np.float64)
        self._dx_batch = np.empty((2 * n + 1, 15), dtype=np.float64)
        self._p_ukf_out = np.empty((n, n), dtype=np.float64)
        self._dptr = backend._dptr

    def _sigma_points(self) -> np.ndarray:
        chol = self._chol
        if chol is None:
            ps, chol = _ensure_psd_with_chol(self.P)
            self.P = ps
            self._chol_buf[:] = chol
            self._chol = self._chol_buf
            chol = self._chol_buf

        c_lib = self.backend._c_batch_lib
        if c_lib is not None:
            dptr = self._dptr
            c_lib.ins_ukf_sigma_points_c(
                self._scale,
                self.x.ctypes.data_as(dptr),
                chol.ctypes.data_as(dptr),
                self._sigmas.ctypes.data_as(dptr),
            )
            return self._sigmas

        sqrt_p_t = (chol * self._scale).T
        dx = self._dx_sig
        dx[1:16] = sqrt_p_t
        dx[16:] = -sqrt_p_t

        sigmas = self._sigmas
        xv = self.x
        sigmas[:, 0:6] = xv[0:6] + dx[:, 0:6]
        sigmas[:, 10:16] = xv[10:16] + dx[:, 9:15]

        th = dx[:, 6:9]
        ang = np.sqrt(th[:, 0] * th[:, 0] + th[:, 1] * th[:, 1] + th[:, 2] * th[:, 2])
        half = 0.5 * ang
        small = ang < 1e-10
        safe_ang = np.where(small, 1.0, ang)
        s = np.where(small, 0.5, np.sin(half) / safe_ang)
        dq_w = np.where(small, 1.0, np.cos(half))
        dq_x = th[:, 0] * s
        dq_y = th[:, 1] * s
        dq_z = th[:, 2] * s
        w1, x1, y1, z1 = float(xv[6]), float(xv[7]), float(xv[8]), float(xv[9])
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

    def _so3_log_batch_into(self, qs: np.ndarray, q_ref: np.ndarray, out: np.ndarray) -> None:
        w1, x1, y1, z1 = float(q_ref[0]), -float(q_ref[1]), -float(q_ref[2]), -float(q_ref[3])
        w2, x2, y2, z2 = qs[:, 0], qs[:, 1], qs[:, 2], qs[:, 3]
        qw = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        qx = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        qy = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        qz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
        sgn = np.where(qw < 0.0, -1.0, 1.0)
        qw *= sgn
        qx *= sgn
        qy *= sgn
        qz *= sgn
        vnorm = np.sqrt(qx * qx + qy * qy + qz * qz)
        small = vnorm < 1e-12
        scale = np.where(small, 2.0, 2.0 * np.arctan2(vnorm, qw) / np.where(small, 1.0, vnorm))
        out[:, 0] = qx * scale
        out[:, 1] = qy * scale
        out[:, 2] = qz * scale

    @staticmethod
    def _so3_log_batch(qs: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
        """Compute ``so3_log(conj(q_ref) * q_i)`` for a batch ``qs`` of shape ``(N, 4)``."""
        w1, x1, y1, z1 = float(q_ref[0]), -float(q_ref[1]), -float(q_ref[2]), -float(q_ref[3])
        w2, x2, y2, z2 = qs[:, 0], qs[:, 1], qs[:, 2], qs[:, 3]
        qw = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        qx = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        qy = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        qz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
        sgn = np.where(qw < 0.0, -1.0, 1.0)
        qw *= sgn
        qx *= sgn
        qy *= sgn
        qz *= sgn
        vnorm = np.sqrt(qx * qx + qy * qy + qz * qz)
        small = vnorm < 1e-12
        scale = np.where(small, 2.0, 2.0 * np.arctan2(vnorm, qw) / np.where(small, 1.0, vnorm))
        out = np.empty((qs.shape[0], 3), dtype=np.float64)
        out[:, 0] = qx * scale
        out[:, 1] = qy * scale
        out[:, 2] = qz * scale
        return out

    def _manifold_mean(self, sigmas: np.ndarray, x_init: np.ndarray) -> np.ndarray:
        mean = self._x_next
        mean[0:6] = self._wm @ sigmas[:, 0:6]
        mean[10:16] = self._wm @ sigmas[:, 10:16]
        q_mean = quat_norm(x_init[6:10])
        qs = sigmas[:, 6:10]
        dth = self._dtheta_buf
        for _ in range(5):
            self._so3_log_batch_into(qs, q_mean, dth)
            dtheta_sum = self._wm @ dth
            q_mean = quat_norm(quat_mul(q_mean, so3_exp(dtheta_sum)))
            if float(dtheta_sum[0] ** 2 + dtheta_sum[1] ** 2 + dtheta_sum[2] ** 2) < 1e-24:
                break
        mean[6:10] = q_mean
        return mean

    def _boxminus_batch(self, sigmas: np.ndarray, x_ref: np.ndarray) -> np.ndarray:
        out = self._dx_batch
        c_lib = self.backend._c_batch_lib
        if c_lib is not None:
            dptr = self._dptr
            c_lib.ins_ukf_boxminus_batch_c(
                sigmas.shape[0],
                sigmas.ctypes.data_as(dptr),
                x_ref.ctypes.data_as(dptr),
                out.ctypes.data_as(dptr),
            )
            return out
        out[:, 0:6] = sigmas[:, 0:6] - x_ref[0:6]
        self._so3_log_batch_into(sigmas[:, 6:10], x_ref[6:10], out[:, 6:9])
        out[:, 9:15] = sigmas[:, 10:16] - x_ref[10:16]
        return out

    def predict(self, t_s: float, dt_s: float, imu: IMUReading) -> None:
        u = self._last_u
        fm = imu.f_meas_b
        wm = imu.omega_meas_b
        u[0], u[1], u[2] = fm[0], fm[1], fm[2]
        u[3], u[4], u[5] = wm[0], wm[1], wm[2]

        c_lib = self.backend._c_batch_lib
        if c_lib is not None:
            chol = self._chol
            if chol is None:
                ps, chol_new = _ensure_psd_with_chol(self.P)
                self.P = ps
                self._chol_buf[:] = chol_new
                self._chol = self._chol_buf
                chol = self._chol_buf
            dptr = self._dptr
            rc = c_lib.ins_ukf_predict_stage1_c(
                float(t_s),
                float(dt_s),
                self._scale,
                self._wm.ctypes.data_as(dptr),
                self._wc.ctypes.data_as(dptr),
                self.x.ctypes.data_as(dptr),
                chol.ctypes.data_as(dptr),
                u.ctypes.data_as(dptr),
                self.p_base.ctypes.data_as(dptr),
                self.backend._p_u_slots_c,
                self._x_next.ctypes.data_as(dptr),
                self._p_ukf_out.ctypes.data_as(dptr),
            )
            if rc != 0:
                raise RuntimeError(f"ins_ukf_predict_stage1_c failed with {rc}")
            _, gam = self.backend.phi_gamma_views(t_s, dt_s, self._x_next, u, self.p_base)
            qd = self._fill_q_u_diag(dt_s, u)
            dg = self._q_b_bg_dens * dt_s if dt_s > 0.0 else 0.0
            da = self._q_b_ba_dens * dt_s if dt_s > 0.0 else 0.0
            self.x[:] = self._x_next
            chol_rc = c_lib.ins_ukf_add_qd_and_chol_c(
                self._p_ukf_out.ctypes.data_as(dptr),
                gam.ctypes.data_as(dptr),
                qd.ctypes.data_as(dptr),
                dg,
                da,
                self._chol_buf.ctypes.data_as(dptr),
            )
            if chol_rc == 0:
                self.P[:] = self._p_ukf_out
                self._chol = self._chol_buf
            else:
                self.P, chol_new = _ensure_psd_with_chol(self._p_ukf_out)
                self._chol_buf[:] = chol_new
                self._chol = self._chol_buf
            return

        sigmas = self._sigma_points()
        sigmas_next = self.backend.step_rk2_batch(t_s, dt_s, sigmas, u, self.p_base)
        x_mean = self._manifold_mean(sigmas_next, sigmas_next[0])

        dx_mat = self._boxminus_batch(sigmas_next, x_mean)
        p_pred = (dx_mat.T * self._wc) @ dx_mat

        _, gam = self.backend.phi_gamma_views(t_s, dt_s, x_mean, u, self.p_base)
        qd = self._fill_q_u_diag(dt_s, u)
        np.multiply(gam, qd, out=self._gam_tmp)
        p_pred += self._gam_tmp @ gam.T
        if dt_s > 0.0:
            dg = self._q_b_bg_dens * dt_s
            da = self._q_b_ba_dens * dt_s
            p_pred[9, 9] += dg
            p_pred[10, 10] += dg
            p_pred[11, 11] += dg
            p_pred[12, 12] += da
            p_pred[13, 13] += da
            p_pred[14, 14] += da
        self.x[:] = x_mean
        self.P, self._chol = _ensure_psd_with_chol(p_pred)

    def update_gps(self, t_s: float, gps: GPSReading) -> np.ndarray | None:
        if not gps.valid:
            return None
        z = np.concatenate([gps.r_gps_eci, gps.v_gps_eci])
        sigmas = self._sigma_points()
        z_sigmas = self.backend.h_gps_batch(t_s, sigmas, self._last_u, self.p_base)
        z_mean = self._wm @ z_sigmas
        dz = z_sigmas - z_mean
        dx_mat = self._boxminus_batch(sigmas, self.x)

        p_zz = (dz.T * self._wc) @ dz + self.R_gps
        p_xz = (dx_mat.T * self._wc) @ dz
        k_gain = np.linalg.solve(p_zz, p_xz.T).T
        innov = z - z_mean
        self.x = boxplus(self.x, k_gain @ innov)
        self.P, chol_new = _ensure_psd_with_chol(self.P - k_gain @ p_zz @ k_gain.T)
        self._chol_buf[:] = chol_new
        self._chol = self._chol_buf
        return innov
