"""Rumoca StrapdownINS backend (C99 ODE + C99 batch RK2/GPS/UKF + CasADi AD / C-compiled Jacobians)."""

from __future__ import annotations

import ctypes
import importlib.util
import subprocess
from pathlib import Path
from typing import Any

import casadi as ca
import numpy as np

from controller.gnc.manifold import ca_boxminus, ca_boxplus, quat_norm
from sim.py.plant_wrapper import CPlant

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BUILD_DIR = REPO_ROOT / "build"

_INS_BATCH_VERSION = 2

_INS_BATCH_C_SRC = r"""
#include <math.h>
#include <string.h>
#include "RocketModel_Navigation_StrapdownINS_ode.h"

#define INS_N_STATE RUMOCA_ROCKETMODEL_NAVIGATION_STRAPDOWNINS_DERIVATIVE_LEN
#define INS_Y_LEN   RUMOCA_ROCKETMODEL_NAVIGATION_STRAPDOWNINS_Y_LEN
#define INS_P_LEN   RUMOCA_ROCKETMODEL_NAVIGATION_STRAPDOWNINS_P_LEN
#define UKF_N       15
#define UKF_NSIG    31

int ins_batch_version_c(void)
{
    return 2;
}

static inline void norm_quat_pos(double *q)
{
    double n = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (n < 1e-15) {
        q[0] = 1.0; q[1] = 0.0; q[2] = 0.0; q[3] = 0.0;
        return;
    }
    double inv = (q[0] < 0.0) ? (-1.0 / n) : (1.0 / n);
    q[0] *= inv; q[1] *= inv; q[2] *= inv; q[3] *= inv;
}

static inline void so3_exp_c(double tx, double ty, double tz, double *dq)
{
    double ang = sqrt(tx * tx + ty * ty + tz * tz);
    if (ang < 1e-10) {
        double hx = 0.5 * tx, hy = 0.5 * ty, hz = 0.5 * tz;
        double inv = 1.0 / sqrt(1.0 + hx * hx + hy * hy + hz * hz);
        dq[0] = inv; dq[1] = hx * inv; dq[2] = hy * inv; dq[3] = hz * inv;
    } else {
        double half = 0.5 * ang;
        double s = sin(half) / ang;
        dq[0] = cos(half); dq[1] = tx * s; dq[2] = ty * s; dq[3] = tz * s;
    }
}

static inline void quat_mul_norm_pos(const double *a, const double *b, double *out)
{
    double w1 = a[0], x1 = a[1], y1 = a[2], z1 = a[3];
    double w2 = b[0], x2 = b[1], y2 = b[2], z2 = b[3];
    out[0] = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2;
    out[1] = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2;
    out[2] = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2;
    out[3] = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2;
    norm_quat_pos(out);
}

static inline void so3_log_rel_c(const double *q, const double *q_ref, double *out)
{
    /* so3_log(conj(q_ref) * q) */
    double w1 = q_ref[0], x1 = -q_ref[1], y1 = -q_ref[2], z1 = -q_ref[3];
    double w2 = q[0],     x2 =  q[1],     y2 =  q[2],     z2 =  q[3];
    double qw = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2;
    double qx = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2;
    double qy = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2;
    double qz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2;
    if (qw < 0.0) {
        qw = -qw; qx = -qx; qy = -qy; qz = -qz;
    }
    double vn = sqrt(qx * qx + qy * qy + qz * qz);
    double s = (vn < 1e-12) ? 2.0 : (2.0 * atan2(vn, qw) / vn);
    out[0] = qx * s;
    out[1] = qy * s;
    out[2] = qz * s;
}

static int cholesky_15(const double *A, double *L)
{
    memset(L, 0, UKF_N * UKF_N * sizeof(double));
    for (int i = 0; i < UKF_N; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = A[i * UKF_N + j];
            for (int k = 0; k < j; ++k) {
                sum -= L[i * UKF_N + k] * L[j * UKF_N + k];
            }
            if (i == j) {
                if (!(sum > 0.0)) return 1;
                L[i * UKF_N + j] = sqrt(sum);
            } else {
                L[i * UKF_N + j] = sum / L[j * UKF_N + j];
            }
        }
    }
    return 0;
}

void ins_ukf_sigma_points_c(
    double scale,
    const double *x_in,
    const double *chol_in,
    double *sigmas_out
)
{
    memcpy(sigmas_out, x_in, 16 * sizeof(double));
    for (int j = 0; j < UKF_N; ++j) {
        double dx[UKF_N];
        for (int k = 0; k < UKF_N; ++k) {
            dx[k] = (k < j) ? 0.0 : (scale * chol_in[k * UKF_N + j]);
        }
        double dq_p[4], dq_m[4];
        so3_exp_c(dx[6], dx[7], dx[8], dq_p);
        dq_m[0] = dq_p[0]; dq_m[1] = -dq_p[1]; dq_m[2] = -dq_p[2]; dq_m[3] = -dq_p[3];

        double *sp = sigmas_out + (1 + j) * 16;
        double *sm = sigmas_out + (1 + UKF_N + j) * 16;
        for (int k = 0; k < 6; ++k) {
            sp[k] = x_in[k] + dx[k];
            sm[k] = x_in[k] - dx[k];
        }
        quat_mul_norm_pos(x_in + 6, dq_p, sp + 6);
        quat_mul_norm_pos(x_in + 6, dq_m, sm + 6);
        for (int k = 0; k < 6; ++k) {
            sp[10 + k] = x_in[10 + k] + dx[9 + k];
            sm[10 + k] = x_in[10 + k] - dx[9 + k];
        }
    }
}

void ins_ukf_boxminus_batch_c(
    int n_pts,
    const double *sigmas,
    const double *x_ref,
    double *dx_out
)
{
    for (int i = 0; i < n_pts; ++i) {
        const double *si = sigmas + i * 16;
        double *di = dx_out + i * UKF_N;
        for (int k = 0; k < 6; ++k) di[k] = si[k] - x_ref[k];
        so3_log_rel_c(si + 6, x_ref + 6, di + 6);
        for (int k = 0; k < 6; ++k) di[9 + k] = si[10 + k] - x_ref[10 + k];
    }
}

int ins_ukf_predict_stage1_c(
    double t,
    double dt,
    double scale,
    const double *wm,
    const double *wc,
    const double *x_in,
    const double *chol_in,
    const double *u,
    const double *p_base,
    const int *p_u_slots,
    double *x_out,
    double *p_out
)
{
    double sigmas[UKF_NSIG * 16];
    double sigmas_next[UKF_NSIG * 16];
    double p_work[INS_P_LEN];
    double y_buf[INS_Y_LEN];
    double dx_buf[INS_N_STATE];

    ins_ukf_sigma_points_c(scale, x_in, chol_in, sigmas);

    memcpy(p_work, p_base, sizeof(p_work));
    for (int j = 0; j < 6; ++j) p_work[p_u_slots[j]] = u[j];

    const double half_dt = 0.5 * dt;
    const double t_mid = t + half_dt;
    for (int k = 0; k < 6; ++k) {
        x_out[k] = 0.0;
        x_out[10 + k] = 0.0;
    }

    for (int i = 0; i < UKF_NSIG; ++i) {
        const double *xi = sigmas + i * 16;
        double *oi = sigmas_next + i * 16;
        memcpy(y_buf, xi, 16 * sizeof(double));
        int rc = RocketModel_Navigation_StrapdownINS_derivative_rhs(t, y_buf, p_work, dx_buf);
        if (rc != 0) return rc;
        for (int k = 0; k < 16; ++k) y_buf[k] = xi[k] + half_dt * dx_buf[k];
        rc = RocketModel_Navigation_StrapdownINS_derivative_rhs(t_mid, y_buf, p_work, dx_buf);
        if (rc != 0) return rc;
        for (int k = 0; k < 16; ++k) oi[k] = xi[k] + dt * dx_buf[k];
        norm_quat_pos(oi + 6);

        double wmi = wm[i];
        for (int k = 0; k < 6; ++k) {
            x_out[k] += wmi * oi[k];
            x_out[10 + k] += wmi * oi[10 + k];
        }
    }

    /* Iterative SO(3) Karcher mean */
    double q_mean[4];
    memcpy(q_mean, sigmas_next + 6, 4 * sizeof(double));
    norm_quat_pos(q_mean);
    for (int it = 0; it < 5; ++it) {
        double dth_sum[3] = {0.0, 0.0, 0.0};
        for (int i = 0; i < UKF_NSIG; ++i) {
            double dth[3];
            so3_log_rel_c(sigmas_next + i * 16 + 6, q_mean, dth);
            double wmi = wm[i];
            dth_sum[0] += wmi * dth[0];
            dth_sum[1] += wmi * dth[1];
            dth_sum[2] += wmi * dth[2];
        }
        double dq[4], q_next[4];
        so3_exp_c(dth_sum[0], dth_sum[1], dth_sum[2], dq);
        quat_mul_norm_pos(q_mean, dq, q_next);
        memcpy(q_mean, q_next, 4 * sizeof(double));
        if (dth_sum[0] * dth_sum[0] + dth_sum[1] * dth_sum[1] + dth_sum[2] * dth_sum[2] < 1e-24) {
            break;
        }
    }
    memcpy(x_out + 6, q_mean, 4 * sizeof(double));

    /* Weighted sample covariance (upper triangle, then mirror) */
    memset(p_out, 0, UKF_N * UKF_N * sizeof(double));
    for (int i = 0; i < UKF_NSIG; ++i) {
        const double *si = sigmas_next + i * 16;
        double di[UKF_N];
        for (int k = 0; k < 6; ++k) di[k] = si[k] - x_out[k];
        so3_log_rel_c(si + 6, q_mean, di + 6);
        for (int k = 0; k < 6; ++k) di[9 + k] = si[10 + k] - x_out[10 + k];

        double wci = wc[i];
        for (int r = 0; r < UKF_N; ++r) {
            double wr = wci * di[r];
            double *pr = p_out + r * UKF_N;
            for (int c = r; c < UKF_N; ++c) {
                pr[c] += wr * di[c];
            }
        }
    }
    for (int r = 0; r < UKF_N; ++r) {
        for (int c = r + 1; c < UKF_N; ++c) {
            p_out[c * UKF_N + r] = p_out[r * UKF_N + c];
        }
    }
    return 0;
}

int ins_ukf_add_qd_and_chol_c(
    double *p_io,
    const double *gam_f,    /* [15*6] F-order from CasADi */
    const double *q_u_diag, /* [6] */
    double q_b_bg_dt,
    double q_b_ba_dt,
    double *chol_out
)
{
    for (int r = 0; r < UKF_N; ++r) {
        for (int c = r; c < UKF_N; ++c) {
            double add = 0.0;
            for (int k = 0; k < 6; ++k) {
                add += gam_f[k * UKF_N + r] * q_u_diag[k] * gam_f[k * UKF_N + c];
            }
            p_io[r * UKF_N + c] += add;
        }
    }
    p_io[9 * UKF_N + 9] += q_b_bg_dt;
    p_io[10 * UKF_N + 10] += q_b_bg_dt;
    p_io[11 * UKF_N + 11] += q_b_bg_dt;
    p_io[12 * UKF_N + 12] += q_b_ba_dt;
    p_io[13 * UKF_N + 13] += q_b_ba_dt;
    p_io[14 * UKF_N + 14] += q_b_ba_dt;
    /* Symmetrize */
    for (int r = 0; r < UKF_N; ++r) {
        for (int c = r + 1; c < UKF_N; ++c) {
            double v = p_io[r * UKF_N + c];
            p_io[c * UKF_N + r] = v;
        }
    }
    return cholesky_15(p_io, chol_out);
}

int ins_step_rk2_batch_c(
    double t,
    double dt,
    int n_pts,
    const double *xs,
    const double *u,
    const double *p_base,
    const int *p_u_slots,
    double *out
)
{
    double p_work[INS_P_LEN];
    double y_buf[INS_Y_LEN];
    double dx_buf[INS_N_STATE];
    memcpy(p_work, p_base, sizeof(p_work));
    for (int j = 0; j < 6; ++j) {
        p_work[p_u_slots[j]] = u[j];
    }
    const double half_dt = 0.5 * dt;
    const double t_mid = t + half_dt;
    for (int i = 0; i < n_pts; ++i) {
        const double *xi = xs + i * INS_N_STATE;
        double *oi = out + i * INS_N_STATE;
        memcpy(y_buf, xi, INS_N_STATE * sizeof(double));
        int rc = RocketModel_Navigation_StrapdownINS_derivative_rhs(t, y_buf, p_work, dx_buf);
        if (rc != 0) return rc;
        for (int k = 0; k < INS_N_STATE; ++k) {
            y_buf[k] = xi[k] + half_dt * dx_buf[k];
        }
        rc = RocketModel_Navigation_StrapdownINS_derivative_rhs(t_mid, y_buf, p_work, dx_buf);
        if (rc != 0) return rc;
        for (int k = 0; k < INS_N_STATE; ++k) {
            oi[k] = xi[k] + dt * dx_buf[k];
        }
        norm_quat_pos(oi + 6);
    }
    return 0;
}

int ins_h_gps_batch_c(
    double t,
    int n_pts,
    const double *xs,
    const double *u,
    const double *p_base,
    const int *p_u_slots,
    int r_gps_slot,
    int v_gps_slot,
    double *out
)
{
    double p_work[INS_P_LEN];
    double y_buf[INS_Y_LEN];
    memcpy(p_work, p_base, sizeof(p_work));
    for (int j = 0; j < 6; ++j) {
        p_work[p_u_slots[j]] = u[j];
    }
    for (int i = 0; i < n_pts; ++i) {
        const double *xi = xs + i * INS_N_STATE;
        double *oi = out + i * 6;
        memcpy(y_buf, xi, INS_N_STATE * sizeof(double));
        int rc = RocketModel_Navigation_StrapdownINS_refresh_algebraics(t, y_buf, p_work);
        if (rc != 0) return rc;
        oi[0] = y_buf[r_gps_slot];
        oi[1] = y_buf[r_gps_slot + 1];
        oi[2] = y_buf[r_gps_slot + 2];
        oi[3] = y_buf[v_gps_slot];
        oi[4] = y_buf[v_gps_slot + 1];
        oi[5] = y_buf[v_gps_slot + 2];
    }
    return 0;
}
"""


def _load_casadi_ins_module(casadi_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("rumoca_ins_casadi", casadi_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load CasADi module from {casadi_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_casadi_gps_fn(casadi_path: Path, r_gps_slot: int, v_gps_slot: int) -> ca.Function:
    """Build CasADi GPS observation function directly from Rumoca StrapdownINS_casadi.py.

    Reuses the exact algebraic assignments emitted by Rumoca inside ``_build_rhs``
    so there is zero duplication of lever-arm kinematics or frame transforms.
    """
    src = casadi_path.read_text(encoding="utf-8")
    target = "xdot = ca.vertcat(*out)\n\treturn ca.Function('rhs', [t, x, u, p], [xdot], ['t', 'x', 'u', 'p'], ['xdot'])"
    if target not in src:
        raise ValueError(f"Unexpected Rumoca CasADi export structure in {casadi_path}")
    obs_expr = ", ".join(
        [f"y[{r_gps_slot + i}]" for i in range(3)] + [f"y[{v_gps_slot + i}]" for i in range(3)]
    )
    patched = src.replace(
        target,
        f"z_gps = ca.vertcat({obs_expr})\n\treturn ca.Function('h_gps', [t, x, u, p], [z_gps], ['t', 'x', 'u', 'p'], ['z_gps'])",
    )
    ns: dict[str, Any] = {}
    exec(compile(patched, f"{casadi_path}#h_gps", "exec"), ns)  # noqa: S102
    return ns["rhs"]


class RumocaINSBackend:
    """Shared Rumoca-generated C99 ODE, C99 batch/UKF kernels, and CasADi AD Jacobian backend."""

    def __init__(self, build_dir: Path = BUILD_DIR, compile_c_jac: bool = True) -> None:
        self.build_dir = Path(build_dir)
        self.plant = CPlant.from_build("ins", build_dir=self.build_dir)
        self.r_gps_slot = self.plant.y_slot("r_gps_eci")
        self.v_gps_slot = self.plant.y_slot("v_gps_eci")
        self.p_r_gps_slot = self.plant.p_slot("r_gps_wrt_imu_b")
        self.p_inv_tau_bg = self.plant.p_slot("inv_tau_bg")
        self.p_inv_tau_ba = self.plant.p_slot("inv_tau_ba")
        self.p_qnorm = self.plant.p_slot("qnorm_gain")
        self.p_j2 = self.plant.p_slot("gravity_j2_scale")
        self.p_u_slots = [
            self.plant.p_slot(k)
            for k in ("f_imu_bx", "f_imu_by", "f_imu_bz", "omega_imu_bx", "omega_imu_by", "omega_imu_bz")
        ]
        self._p_u_slots_c = (ctypes.c_int * 6)(*self.p_u_slots)

        casadi_path = self.build_dir / "casadi" / "StrapdownINS_casadi.py"
        mod = _load_casadi_ins_module(casadi_path)
        self.n_p = int(mod.N_P)
        self.rhs_ca: ca.Function = mod.rhs
        self.h_gps_ca: ca.Function = _build_casadi_gps_fn(casadi_path, self.r_gps_slot, self.v_gps_slot)

        self.phi_gamma_fn, self.h_jac_fn = self._build_ad_functions()
        self._c_jac_lib = self._load_or_compile_c_jac() if compile_c_jac else None
        self._c_batch_lib = self._load_or_compile_c_batch() if compile_c_jac else None
        self._init_c_jac_buffers()

        self._p_work = self.plant.default_p.copy()
        self._p_ptr = self.plant.dptr(self._p_work)
        self._last_p_base: np.ndarray | None = None
        self._rk2_out = np.zeros(16, dtype=np.float64)
        self._rk2_out_ptr = self._rk2_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        self._rk2_batch_out: np.ndarray | None = None
        self._h_gps_batch_out: np.ndarray | None = None

    def _build_ad_functions(self) -> tuple[ca.Function, ca.Function]:
        t = ca.MX.sym("t")
        dt = ca.MX.sym("dt")
        x = ca.MX.sym("x", 16)
        u = ca.MX.sym("u", 6)
        p = ca.MX.sym("p", self.n_p)
        dx = ca.MX.sym("dx", 15)
        wu = ca.MX.sym("wu", 6)

        def rk2_step(xc: ca.MX, uc: ca.MX) -> ca.MX:
            k1 = self.rhs_ca(t, xc, uc, p)
            xm = xc + 0.5 * dt * k1
            k2 = self.rhs_ca(t + 0.5 * dt, xm, uc, p)
            return xc + dt * k2

        x_nom_next = rk2_step(x, u)
        x_pert_next = rk2_step(ca_boxplus(x, dx), u + wu)
        err_next = ca_boxminus(x_pert_next, x_nom_next)

        phi_expr = ca.densify(ca.substitute(ca.jacobian(err_next, dx), ca.vertcat(dx, wu), ca.DM.zeros(21)))
        gam_expr = ca.densify(ca.substitute(ca.jacobian(err_next, wu), ca.vertcat(dx, wu), ca.DM.zeros(21)))
        phi_gam_fn = ca.Function(
            "ins_phi_gamma",
            [t, dt, x, u, p],
            [phi_expr, gam_expr],
            ["t", "dt", "x", "u", "p"],
            ["Phi", "Gamma"],
        )

        z_pert = self.h_gps_ca(t, ca_boxplus(x, dx), u, p)
        h_expr = ca.densify(ca.substitute(ca.jacobian(z_pert, dx), dx, ca.DM.zeros(15)))
        h_jac_fn = ca.Function(
            "ins_h_jac",
            [t, x, u, p],
            [h_expr],
            ["t", "x", "u", "p"],
            ["H"],
        )
        return phi_gam_fn, h_jac_fn

    def _load_or_compile_c_jac(self) -> ctypes.CDLL | None:
        c_dir = self.build_dir / "c_ins_jac"
        so_path = self.build_dir / "libins_mekf_jac.so"
        c_path = c_dir / "ins_mekf_jac.c"
        casadi_src = self.build_dir / "casadi" / "StrapdownINS_casadi.py"
        try:
            need_build = not so_path.exists()
            if not need_build and casadi_src.exists():
                need_build = casadi_src.stat().st_mtime > so_path.stat().st_mtime
            if not need_build:
                chk = ctypes.CDLL(str(so_path))
                chk.ins_phi_gamma_sparsity_out.restype = ctypes.POINTER(ctypes.c_longlong)
                chk.ins_phi_gamma_sparsity_out.argtypes = [ctypes.c_int]
                sp0 = chk.ins_phi_gamma_sparsity_out(0)
                nrow, ncol = int(sp0[0]), int(sp0[1])
                nnz = int(sp0[2 + ncol])
                if nnz != nrow * ncol:
                    need_build = True
            if need_build:
                c_dir.mkdir(parents=True, exist_ok=True)
                gen = ca.CodeGenerator("ins_mekf_jac.c", {"with_header": True})
                gen.add(self.phi_gamma_fn)
                gen.add(self.h_jac_fn)
                gen.generate(str(c_dir) + "/")
                subprocess.run(
                    ["gcc", "-O3", "-fPIC", "-shared", str(c_path), "-lm", "-o", str(so_path)],
                    check=True,
                )
            lib = ctypes.CDLL(str(so_path))
            dptr = ctypes.POINTER(ctypes.c_double)
            cptr_ptr = ctypes.POINTER(dptr)
            i64_ptr = ctypes.POINTER(ctypes.c_longlong)
            for fn_name in ("ins_phi_gamma", "ins_h_jac"):
                fn = getattr(lib, fn_name)
                fn.argtypes = [cptr_ptr, cptr_ptr, i64_ptr, dptr, ctypes.c_int]
                fn.restype = ctypes.c_int
                wk = getattr(lib, f"{fn_name}_work")
                wk.argtypes = [i64_ptr, i64_ptr, i64_ptr, i64_ptr]
                wk.restype = ctypes.c_int
            return lib
        except (OSError, subprocess.SubprocessError, AttributeError, RuntimeError):
            return None

    def _load_or_compile_c_batch(self) -> ctypes.CDLL | None:
        c_ins_dir = self.build_dir / "c_ins"
        ins_c = c_ins_dir / "RocketModel_Navigation_StrapdownINS_ode.c"
        c_dir = self.build_dir / "c_ins_batch"
        c_path = c_dir / f"ins_batch_v{_INS_BATCH_VERSION}.c"
        so_path = self.build_dir / f"libins_batch_v{_INS_BATCH_VERSION}.so"
        try:
            need_build = not so_path.exists()
            if not need_build and ins_c.exists():
                need_build = ins_c.stat().st_mtime > so_path.stat().st_mtime
            if need_build:
                c_dir.mkdir(parents=True, exist_ok=True)
                c_path.write_text(_INS_BATCH_C_SRC, encoding="utf-8")
                subprocess.run(
                    [
                        "gcc", "-O3", "-std=c99", "-fPIC", "-shared",
                        "-I", str(c_ins_dir),
                        str(c_path), str(ins_c),
                        "-lm", "-o", str(so_path),
                    ],
                    check=True,
                )
            lib = ctypes.CDLL(str(so_path))
            dptr = ctypes.POINTER(ctypes.c_double)
            iptr = ctypes.POINTER(ctypes.c_int)
            lib.ins_step_rk2_batch_c.argtypes = [
                ctypes.c_double, ctypes.c_double, ctypes.c_int,
                dptr, dptr, dptr, iptr, dptr,
            ]
            lib.ins_step_rk2_batch_c.restype = ctypes.c_int
            lib.ins_h_gps_batch_c.argtypes = [
                ctypes.c_double, ctypes.c_int,
                dptr, dptr, dptr, iptr,
                ctypes.c_int, ctypes.c_int, dptr,
            ]
            lib.ins_h_gps_batch_c.restype = ctypes.c_int
            lib.ins_ukf_sigma_points_c.argtypes = [ctypes.c_double, dptr, dptr, dptr]
            lib.ins_ukf_sigma_points_c.restype = None
            lib.ins_ukf_boxminus_batch_c.argtypes = [ctypes.c_int, dptr, dptr, dptr]
            lib.ins_ukf_boxminus_batch_c.restype = None
            lib.ins_ukf_predict_stage1_c.argtypes = [
                ctypes.c_double, ctypes.c_double, ctypes.c_double,
                dptr, dptr, dptr, dptr, dptr, dptr, iptr, dptr, dptr,
            ]
            lib.ins_ukf_predict_stage1_c.restype = ctypes.c_int
            lib.ins_ukf_add_qd_and_chol_c.argtypes = [
                dptr, dptr, dptr, ctypes.c_double, ctypes.c_double, dptr,
            ]
            lib.ins_ukf_add_qd_and_chol_c.restype = ctypes.c_int
            return lib
        except (OSError, subprocess.SubprocessError, AttributeError):
            return None

    def _init_c_jac_buffers(self) -> None:
        self._dptr = ctypes.POINTER(ctypes.c_double)
        if self._c_jac_lib is None:
            return

        def _alloc(fn_name: str) -> tuple[Any, Any, Any, Any]:
            sz_arg = ctypes.c_longlong(0)
            sz_res = ctypes.c_longlong(0)
            sz_iw = ctypes.c_longlong(0)
            sz_w = ctypes.c_longlong(0)
            getattr(self._c_jac_lib, f"{fn_name}_work")(
                ctypes.byref(sz_arg),
                ctypes.byref(sz_res),
                ctypes.byref(sz_iw),
                ctypes.byref(sz_w),
            )
            args = (self._dptr * max(int(sz_arg.value), 1))()
            res = (self._dptr * max(int(sz_res.value), 1))()
            iw = (ctypes.c_longlong * max(int(sz_iw.value), 1))()
            w = (ctypes.c_double * max(int(sz_w.value), 1))()
            return args, res, iw, w

        self._pg_args, self._pg_res, self._pg_iw, self._pg_w = _alloc("ins_phi_gamma")
        self._hj_args, self._hj_res, self._hj_iw, self._hj_w = _alloc("ins_h_jac")
        self._t_buf = np.zeros(1, dtype=np.float64)
        self._dt_buf = np.zeros(1, dtype=np.float64)
        self._x_buf = np.zeros(16, dtype=np.float64)
        self._u_buf = np.zeros(6, dtype=np.float64)
        self._p_ca_buf = np.zeros(self.n_p, dtype=np.float64)
        self._phi_f = np.zeros((15, 15), dtype=np.float64, order="F")
        self._gam_f = np.zeros((15, 6), dtype=np.float64, order="F")
        self._h_f = np.zeros((6, 15), dtype=np.float64, order="F")

        dptr = self._dptr
        self._pg_args[0] = self._t_buf.ctypes.data_as(dptr)
        self._pg_args[1] = self._dt_buf.ctypes.data_as(dptr)
        self._pg_args[2] = self._x_buf.ctypes.data_as(dptr)
        self._pg_args[3] = self._u_buf.ctypes.data_as(dptr)
        self._pg_args[4] = self._p_ca_buf.ctypes.data_as(dptr)
        self._pg_res[0] = self._phi_f.ctypes.data_as(dptr)
        self._pg_res[1] = self._gam_f.ctypes.data_as(dptr)

        self._hj_args[0] = self._t_buf.ctypes.data_as(dptr)
        self._hj_args[1] = self._x_buf.ctypes.data_as(dptr)
        self._hj_args[2] = self._u_buf.ctypes.data_as(dptr)
        self._hj_args[3] = self._p_ca_buf.ctypes.data_as(dptr)
        self._hj_res[0] = self._h_f.ctypes.data_as(dptr)

    def make_params(
        self,
        r_gps_wrt_imu_b: np.ndarray,
        tau_bg_s: float,
        tau_ba_s: float,
        gravity_j2_scale: float = 1.0,
    ) -> np.ndarray:
        return self.plant.make_params(
            {
                "r_gps_wrt_imu_b": r_gps_wrt_imu_b,
                "inv_tau_bg": 1.0 / tau_bg_s,
                "inv_tau_ba": 1.0 / tau_ba_s,
                "qnorm_gain": 0.0,
                "gravity_j2_scale": gravity_j2_scale,
            }
        )

    def _set_u(self, p_base: np.ndarray, u: np.ndarray) -> None:
        if p_base is not self._last_p_base:
            self._p_work[:] = p_base
            self._last_p_base = p_base
        s0, s1, s2, s3, s4, s5 = self.p_u_slots
        pw = self._p_work
        pw[s0] = u[0]
        pw[s1] = u[1]
        pw[s2] = u[2]
        pw[s3] = u[3]
        pw[s4] = u[4]
        pw[s5] = u[5]

    def step_rk4(self, t: float, dt: float, x: np.ndarray, u: np.ndarray, p_base: np.ndarray) -> np.ndarray:
        """Advance 16-state StrapdownINS via Rumoca C99 RK4 + quaternion renormalization."""
        self._set_u(p_base, u)
        k1 = self.plant.rhs_ptr(t, x, self._p_ptr)
        k2 = self.plant.rhs_ptr(t + 0.5 * dt, x + 0.5 * dt * k1, self._p_ptr)
        k3 = self.plant.rhs_ptr(t + 0.5 * dt, x + 0.5 * dt * k2, self._p_ptr)
        k4 = self.plant.rhs_ptr(t + dt, x + dt * k3, self._p_ptr)
        x_next = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        x_next[6:10] = quat_norm(x_next[6:10])
        return x_next

    def step_rk2(self, t: float, dt: float, x: np.ndarray, u: np.ndarray, p_base: np.ndarray) -> np.ndarray:
        """Advance 16-state StrapdownINS via Rumoca C99 RK2 (midpoint)."""
        out = np.empty(16, dtype=np.float64)
        self.step_rk2_into(t, dt, x, u, p_base, out)
        return out

    def step_rk2_into(
        self,
        t: float,
        dt: float,
        x: np.ndarray,
        u: np.ndarray,
        p_base: np.ndarray,
        out: np.ndarray,
    ) -> None:
        """Advance 16-state StrapdownINS into ``out`` via single-call C99 RK2."""
        if self._c_batch_lib is not None:
            dptr = self._dptr
            rc = self._c_batch_lib.ins_step_rk2_batch_c(
                float(t),
                float(dt),
                1,
                x.ctypes.data_as(dptr),
                u.ctypes.data_as(dptr),
                p_base.ctypes.data_as(dptr),
                self._p_u_slots_c,
                out.ctypes.data_as(dptr),
            )
            if rc != 0:
                raise RuntimeError(f"ins_step_rk2_batch_c failed with {rc}")
            return
        self._set_u(p_base, u)
        k1 = self.plant.rhs_ptr(t, x, self._p_ptr)
        k2 = self.plant.rhs_ptr(t + 0.5 * dt, x + 0.5 * dt * k1, self._p_ptr)
        out[:] = x + dt * k2
        out[6:10] = quat_norm(out[6:10])

    def step_rk2_batch(
        self,
        t: float,
        dt: float,
        xs: np.ndarray,
        u: np.ndarray,
        p_base: np.ndarray,
    ) -> np.ndarray:
        """Advance a batch of ``(N, 16)`` StrapdownINS states via Rumoca C99 RK2."""
        n_pts = xs.shape[0]
        if self._c_batch_lib is not None:
            if self._rk2_batch_out is None or self._rk2_batch_out.shape[0] != n_pts:
                self._rk2_batch_out = np.empty((n_pts, 16), dtype=np.float64)
            out = self._rk2_batch_out
            dptr = self._dptr
            rc = self._c_batch_lib.ins_step_rk2_batch_c(
                float(t),
                float(dt),
                n_pts,
                xs.ctypes.data_as(dptr),
                u.ctypes.data_as(dptr),
                p_base.ctypes.data_as(dptr),
                self._p_u_slots_c,
                out.ctypes.data_as(dptr),
            )
            if rc != 0:
                raise RuntimeError(f"ins_step_rk2_batch_c failed with {rc}")
            return out
        self._set_u(p_base, u)
        rhs = self.plant._rhs
        y_buf = self.plant._y_buf
        y_ptr = self.plant._y_ptr
        dx_buf = self.plant._dx_buf
        dx_ptr = self.plant._dx_ptr
        p_ptr = self._p_ptr
        t0 = float(t)
        tm = t0 + 0.5 * dt
        half_dt = 0.5 * dt
        out = np.empty_like(xs)
        for i in range(n_pts):
            xi = xs[i]
            y_buf[:16] = xi
            rhs(t0, y_ptr, p_ptr, dx_ptr)
            y_buf[:16] = xi + half_dt * dx_buf
            rhs(tm, y_ptr, p_ptr, dx_ptr)
            out[i] = xi + dt * dx_buf
        q = out[:, 6:10]
        qn = np.linalg.norm(q, axis=1, keepdims=True)
        q /= np.where(qn > 1e-15, qn, 1.0)
        flip = q[:, 0] < 0.0
        if np.any(flip):
            q[flip] = -q[flip]
        return out

    def h_gps(self, t: float, x: np.ndarray, u: np.ndarray, p_base: np.ndarray) -> np.ndarray:
        """Evaluate predicted GPS antenna ``[r_gps_eci, v_gps_eci]`` via Rumoca C99."""
        self._set_u(p_base, u)
        y = self.plant.refresh_ptr(t, x, self._p_ptr)
        return np.concatenate(
            [y[self.r_gps_slot : self.r_gps_slot + 3], y[self.v_gps_slot : self.v_gps_slot + 3]]
        ).copy()

    def h_gps_batch(
        self,
        t: float,
        xs: np.ndarray,
        u: np.ndarray,
        p_base: np.ndarray,
    ) -> np.ndarray:
        """Evaluate predicted GPS ``[r_gps_eci, v_gps_eci]`` for a batch ``(N, 16)`` via Rumoca C99."""
        n_pts = xs.shape[0]
        if self._c_batch_lib is not None:
            if self._h_gps_batch_out is None or self._h_gps_batch_out.shape[0] != n_pts:
                self._h_gps_batch_out = np.empty((n_pts, 6), dtype=np.float64)
            out = self._h_gps_batch_out
            dptr = self._dptr
            rc = self._c_batch_lib.ins_h_gps_batch_c(
                float(t),
                n_pts,
                xs.ctypes.data_as(dptr),
                u.ctypes.data_as(dptr),
                p_base.ctypes.data_as(dptr),
                self._p_u_slots_c,
                self.r_gps_slot,
                self.v_gps_slot,
                out.ctypes.data_as(dptr),
            )
            if rc != 0:
                raise RuntimeError(f"ins_h_gps_batch_c failed with {rc}")
            return out
        self._set_u(p_base, u)
        refresh = self.plant._refresh
        y_buf = self.plant._y_buf
        y_ptr = self.plant._y_ptr
        p_ptr = self._p_ptr
        r_s = self.r_gps_slot
        v_s = self.v_gps_slot
        t0 = float(t)
        out = np.empty((n_pts, 6), dtype=np.float64)
        for i in range(n_pts):
            y_buf[:16] = xs[i]
            refresh(t0, y_ptr, p_ptr)
            out[i, 0:3] = y_buf[r_s : r_s + 3]
            out[i, 3:6] = y_buf[v_s : v_s + 3]
        return out

    def phi_gamma_views(
        self,
        t: float,
        dt: float,
        x: np.ndarray,
        u: np.ndarray,
        p_base: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``(Phi_15, Gamma_15)`` returning internal reusable F-order buffers (zero copy)."""
        if self._c_jac_lib is not None:
            self._t_buf[0] = float(t)
            self._dt_buf[0] = float(dt)
            self._x_buf[:] = x
            self._u_buf[:] = u
            self._p_ca_buf[:] = p_base[: self.n_p]
            rc = self._c_jac_lib.ins_phi_gamma(
                self._pg_args, self._pg_res, self._pg_iw, self._pg_w, 0
            )
            if rc != 0:
                raise RuntimeError(f"ins_phi_gamma C kernel returned {rc}")
            return self._phi_f, self._gam_f
        p_ca = np.ascontiguousarray(p_base[: self.n_p], dtype=np.float64)
        phi, gam = self.phi_gamma_fn(t, dt, x, u, p_ca)
        return np.array(phi, dtype=np.float64), np.array(gam, dtype=np.float64)

    def phi_gamma(
        self,
        t: float,
        dt: float,
        x: np.ndarray,
        u: np.ndarray,
        p_base: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact CasADi AD discrete error-state transition ``Phi_15`` and noise ``Gamma_15``."""
        phi, gam = self.phi_gamma_views(t, dt, x, u, p_base)
        return np.array(phi, dtype=np.float64, order="C"), np.array(gam, dtype=np.float64, order="C")

    def h_jac(self, t: float, x: np.ndarray, u: np.ndarray, p_base: np.ndarray) -> np.ndarray:
        """Exact CasADi AD GPS measurement Jacobian ``H_6x15``."""
        if self._c_jac_lib is not None:
            self._t_buf[0] = float(t)
            self._x_buf[:] = x
            self._u_buf[:] = u
            self._p_ca_buf[:] = p_base[: self.n_p]
            rc = self._c_jac_lib.ins_h_jac(
                self._hj_args, self._hj_res, self._hj_iw, self._hj_w, 0
            )
            if rc != 0:
                raise RuntimeError(f"ins_h_jac C kernel returned {rc}")
            return np.array(self._h_f, dtype=np.float64, order="C")
        p_ca = np.ascontiguousarray(p_base[: self.n_p], dtype=np.float64)
        return np.array(self.h_jac_fn(t, x, u, p_ca), dtype=np.float64)
