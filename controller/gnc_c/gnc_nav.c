#include "gnc_nav.h"

#include <math.h>
#include <string.h>

#include "dsp/matrix_functions.h"
#include "gnc_executive.h"
#include "gnc_manifold.h"
#include "ins_mekf_jac.h"
#include "RocketModel_Navigation_StrapdownINS_ode.h"

#define INS_N_STATE RUMOCA_ROCKETMODEL_NAVIGATION_STRAPDOWNINS_DERIVATIVE_LEN
#define INS_Y_LEN   RUMOCA_ROCKETMODEL_NAVIGATION_STRAPDOWNINS_Y_LEN
#define INS_P_LEN   RUMOCA_ROCKETMODEL_NAVIGATION_STRAPDOWNINS_P_LEN

typedef char gnc_ins_p_len_check[(INS_P_LEN <= GNC_INS_P_MAX) ? 1 : -1];

/* ==========================================================================
 * CMSIS-DSP f64 matrix helpers (zero malloc, flight-computer safe)
 * ========================================================================== */
static void mat_add_f64(const double *a, const double *b, double *c, int n)
{
    for (int i = 0; i < n; ++i) {
        c[i] = a[i] + b[i];
    }
}

static void mat_mul_f64(const double *A, const double *B, double *C, uint16_t m, uint16_t k, uint16_t n)
{
    arm_matrix_instance_f64 mA, mB, mC;
    arm_mat_init_f64(&mA, m, k, (double *)A);
    arm_mat_init_f64(&mB, k, n, (double *)B);
    arm_mat_init_f64(&mC, m, n, C);
    arm_mat_mult_f64(&mA, &mB, &mC);
}

static void mat_trans_f64(const double *A, double *AT, uint16_t rows, uint16_t cols)
{
    arm_matrix_instance_f64 mA, mAT;
    arm_mat_init_f64(&mA, rows, cols, (double *)A);
    arm_mat_init_f64(&mAT, cols, rows, AT);
    arm_mat_trans_f64(&mA, &mAT);
}

static void mat_sub_f64(const double *A, const double *B, double *C, uint16_t rows, uint16_t cols)
{
    arm_matrix_instance_f64 mA, mB, mC;
    arm_mat_init_f64(&mA, rows, cols, (double *)A);
    arm_mat_init_f64(&mB, rows, cols, (double *)B);
    arm_mat_init_f64(&mC, rows, cols, C);
    arm_mat_sub_f64(&mA, &mB, &mC);
}

/* Compute out = A * P * A^T where A is (m x n), P is (n x n), out is (m x m). */
static void mat_quad_f64(
    const double *A,
    const double *P,
    double *out,
    uint16_t m,
    uint16_t n
)
{
    double tmp[GNC_NE * GNC_NE];
    double AT[GNC_NE * GNC_NE];
    mat_trans_f64(A, AT, m, n);
    mat_mul_f64(A, P, tmp, m, n, n);
    mat_mul_f64(tmp, AT, out, m, n, m);
}

/* Compute out = A * diag(d) * A^T where A is (GNC_NE x GNC_NU or GNC_NZ). */
static void mat_quad_diag_15(const double *A, const double *d, double out[GNC_NE * GNC_NE], uint16_t cols)
{
    double AD[GNC_NE * GNC_NZ];
    double AT[GNC_NZ * GNC_NE];
    for (int r = 0; r < GNC_NE; ++r) {
        for (int c = 0; c < cols; ++c) {
            AD[r * cols + c] = A[r * cols + c] * d[c];
        }
    }
    mat_trans_f64(A, AT, GNC_NE, cols);
    mat_mul_f64(AD, AT, out, GNC_NE, cols, GNC_NE);
}

static void mat_vec_15x6(const double K[GNC_NE * GNC_NZ], const double v[GNC_NZ], double out[GNC_NE])
{
    for (int r = 0; r < GNC_NE; ++r) {
        double acc = 0.0;
        for (int c = 0; c < GNC_NZ; ++c) {
            acc += K[r * GNC_NZ + c] * v[c];
        }
        out[r] = acc;
    }
}

static void mat_symmetrize_f64(double *a, int n)
{
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            double v = 0.5 * (a[i * n + j] + a[j * n + i]);
            a[i * n + j] = v;
            a[j * n + i] = v;
        }
    }
}

/* Solve SPD 6x6 system S * X = B (B is 6x15) via CMSIS-DSP Cholesky + triangular solves. */
static int solve_spd_6x15(const double S[36], const double B[90], double K_15x6[90])
{
    double S_cpy[36], L_buf[36], LT_buf[36], Y_buf[90], X_buf[90];
    memcpy(S_cpy, S, sizeof(S_cpy));
    memset(L_buf, 0, sizeof(L_buf));

    arm_matrix_instance_f64 mS, mL, mLT, mB, mY, mX, mK;
    arm_mat_init_f64(&mS, 6, 6, S_cpy);
    arm_mat_init_f64(&mL, 6, 6, L_buf);
    arm_mat_init_f64(&mLT, 6, 6, LT_buf);
    arm_mat_init_f64(&mB, 6, 15, (double *)B);
    arm_mat_init_f64(&mY, 6, 15, Y_buf);
    arm_mat_init_f64(&mX, 6, 15, X_buf);
    arm_mat_init_f64(&mK, 15, 6, K_15x6);

    if (arm_mat_cholesky_f64(&mS, &mL) != ARM_MATH_SUCCESS) {
        return -1;
    }
    if (arm_mat_solve_lower_triangular_f64(&mL, &mB, &mY) != ARM_MATH_SUCCESS) {
        return -1;
    }
    if (arm_mat_trans_f64(&mL, &mLT) != ARM_MATH_SUCCESS) {
        return -1;
    }
    if (arm_mat_solve_upper_triangular_f64(&mLT, &mY, &mX) != ARM_MATH_SUCCESS) {
        return -1;
    }
    if (arm_mat_trans_f64(&mX, &mK) != ARM_MATH_SUCCESS) {
        return -1;
    }
    return 0;
}

/* Static cyclic Jacobi symmetric eigendecomposition PSD repair (fallback only when
 * CMSIS-DSP Cholesky fails on a near-singular covariance matrix). */
static void jacobi_psd_repair_15(double P[GNC_NE * GNC_NE], double min_eig)
{
    double A[GNC_NE * GNC_NE];
    double V[GNC_NE * GNC_NE];
    memcpy(A, P, sizeof(A));
    mat_symmetrize_f64(A, GNC_NE);
    memset(V, 0, sizeof(V));
    for (int i = 0; i < GNC_NE; ++i) {
        V[i * GNC_NE + i] = 1.0;
    }

    for (int sweep = 0; sweep < 30; ++sweep) {
        double max_off = 0.0;
        for (int p = 0; p < GNC_NE - 1; ++p) {
            for (int q = p + 1; q < GNC_NE; ++q) {
                double apq = fabs(A[p * GNC_NE + q]);
                if (apq > max_off) {
                    max_off = apq;
                }
            }
        }
        if (max_off < 1e-18) {
            break;
        }
        for (int p = 0; p < GNC_NE - 1; ++p) {
            for (int q = p + 1; q < GNC_NE; ++q) {
                double apq = A[p * GNC_NE + q];
                if (fabs(apq) < 1e-22) {
                    continue;
                }
                double app = A[p * GNC_NE + p];
                double aqq = A[q * GNC_NE + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0)
                    ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                    : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                A[p * GNC_NE + p] = app - t * apq;
                A[q * GNC_NE + q] = aqq + t * apq;
                A[p * GNC_NE + q] = 0.0;
                A[q * GNC_NE + p] = 0.0;
                for (int r = 0; r < GNC_NE; ++r) {
                    if (r == p || r == q) {
                        continue;
                    }
                    double arp = A[r * GNC_NE + p];
                    double arq = A[r * GNC_NE + q];
                    A[r * GNC_NE + p] = c * arp - s * arq;
                    A[p * GNC_NE + r] = A[r * GNC_NE + p];
                    A[r * GNC_NE + q] = s * arp + c * arq;
                    A[q * GNC_NE + r] = A[r * GNC_NE + q];
                }
                for (int r = 0; r < GNC_NE; ++r) {
                    double vrp = V[r * GNC_NE + p];
                    double vrq = V[r * GNC_NE + q];
                    V[r * GNC_NE + p] = c * vrp - s * vrq;
                    V[r * GNC_NE + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    double diag[GNC_NE];
    for (int i = 0; i < GNC_NE; ++i) {
        double ev = A[i * GNC_NE + i];
        diag[i] = (ev < min_eig) ? min_eig : ev;
    }
    double VS[GNC_NE * GNC_NE], VT[GNC_NE * GNC_NE];
    for (int r = 0; r < GNC_NE; ++r) {
        for (int c = 0; c < GNC_NE; ++c) {
            VS[r * GNC_NE + c] = V[r * GNC_NE + c] * diag[c];
        }
    }
    mat_trans_f64(V, VT, GNC_NE, GNC_NE);
    mat_mul_f64(VS, VT, P, GNC_NE, GNC_NE, GNC_NE);
    mat_symmetrize_f64(P, GNC_NE);
}

static int ensure_psd_with_chol_15(double P[GNC_NE * GNC_NE], double L[GNC_NE * GNC_NE])
{
    mat_symmetrize_f64(P, GNC_NE);
    memset(L, 0, GNC_NE * GNC_NE * sizeof(double));
    arm_matrix_instance_f64 mP, mL;
    arm_mat_init_f64(&mP, GNC_NE, GNC_NE, P);
    arm_mat_init_f64(&mL, GNC_NE, GNC_NE, L);
    if (arm_mat_cholesky_f64(&mP, &mL) == ARM_MATH_SUCCESS) {
        return 0;
    }
    jacobi_psd_repair_15(P, 1e-18);
    memset(L, 0, GNC_NE * GNC_NE * sizeof(double));
    return (arm_mat_cholesky_f64(&mP, &mL) == ARM_MATH_SUCCESS) ? 0 : -1;
}

/* ==========================================================================
 * Rumoca StrapdownINS + CasADi AD Jacobian wrappers (zero malloc)
 * ========================================================================== */
static void ins_fill_p_work(const GNCNavState *nav, const double u[GNC_NU], double p_work[INS_P_LEN])
{
    memcpy(p_work, nav->p_base, INS_P_LEN * sizeof(double));
    for (int j = 0; j < GNC_NU; ++j) {
        p_work[nav->p_u_slots[j]] = u[j];
    }
}

static int ins_step_rk2(
    const GNCNavState *nav,
    double t,
    double dt,
    const double x_in[GNC_NX],
    const double p_work[INS_P_LEN],
    double x_out[GNC_NX]
)
{
    (void)nav;
    double y_buf[INS_Y_LEN];
    double dx_buf[INS_N_STATE];
    double half_dt = 0.5 * dt;
    memcpy(y_buf, x_in, GNC_NX * sizeof(double));
    int rc = RocketModel_Navigation_StrapdownINS_derivative_rhs(t, y_buf, p_work, dx_buf);
    if (rc != 0) {
        return rc;
    }
    for (int k = 0; k < GNC_NX; ++k) {
        y_buf[k] = x_in[k] + half_dt * dx_buf[k];
    }
    rc = RocketModel_Navigation_StrapdownINS_derivative_rhs(t + half_dt, y_buf, p_work, dx_buf);
    if (rc != 0) {
        return rc;
    }
    for (int k = 0; k < GNC_NX; ++k) {
        x_out[k] = x_in[k] + dt * dx_buf[k];
    }
    gnc_quat_norm_pos(x_out + 6);
    return 0;
}

static int ins_h_gps(
    const GNCNavState *nav,
    double t,
    const double x_in[GNC_NX],
    const double p_work[INS_P_LEN],
    double z_out[GNC_NZ]
)
{
    double y_buf[INS_Y_LEN];
    memcpy(y_buf, x_in, GNC_NX * sizeof(double));
    int rc = RocketModel_Navigation_StrapdownINS_refresh_algebraics(t, y_buf, p_work);
    if (rc != 0) {
        return rc;
    }
    for (int k = 0; k < 3; ++k) {
        z_out[k] = y_buf[nav->y_r_gps_slot + k];
        z_out[3 + k] = y_buf[nav->y_v_gps_slot + k];
    }
    return 0;
}

/* CasADi outputs column-major (F-order) matrices; convert to row-major for CMSIS-DSP. */
static void f_to_c_order(const double *src_f, double *dst_c, int rows, int cols)
{
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst_c[r * cols + c] = src_f[c * rows + r];
        }
    }
}

static int ins_phi_gamma_c(
    const GNCNavState *nav,
    double t,
    double dt,
    const double x[GNC_NX],
    const double u[GNC_NU],
    double phi_c[GNC_NE * GNC_NE],
    double gam_c[GNC_NE * GNC_NU]
)
{
    double phi_f[GNC_NE * GNC_NE];
    double gam_f[GNC_NE * GNC_NU];
    const casadi_real *arg[ins_phi_gamma_SZ_ARG];
    casadi_real *res[ins_phi_gamma_SZ_RES];
    casadi_int iw[ins_phi_gamma_SZ_IW];
    casadi_real w[ins_phi_gamma_SZ_W];
    memset(arg, 0, sizeof(arg));
    memset(res, 0, sizeof(res));
    arg[0] = &t;
    arg[1] = &dt;
    arg[2] = x;
    arg[3] = u;
    arg[4] = nav->p_base;
    res[0] = phi_f;
    res[1] = gam_f;
    int rc = ins_phi_gamma(arg, res, iw, w, 0);
    if (rc != 0) {
        return rc;
    }
    if (phi_c != NULL) {
        f_to_c_order(phi_f, phi_c, GNC_NE, GNC_NE);
    }
    if (gam_c != NULL) {
        f_to_c_order(gam_f, gam_c, GNC_NE, GNC_NU);
    }
    return 0;
}

static int ins_h_jac_c(
    const GNCNavState *nav,
    double t,
    const double x[GNC_NX],
    const double u[GNC_NU],
    double h_c[GNC_NZ * GNC_NE]
)
{
    double h_f[GNC_NZ * GNC_NE];
    const casadi_real *arg[ins_h_jac_SZ_ARG];
    casadi_real *res[ins_h_jac_SZ_RES];
    casadi_int iw[ins_h_jac_SZ_IW];
    casadi_real w[ins_h_jac_SZ_W];
    memset(arg, 0, sizeof(arg));
    memset(res, 0, sizeof(res));
    arg[0] = &t;
    arg[1] = x;
    arg[2] = u;
    arg[3] = nav->p_base;
    res[0] = h_f;
    int rc = ins_h_jac(arg, res, iw, w, 0);
    if (rc != 0) {
        return rc;
    }
    f_to_c_order(h_f, h_c, GNC_NZ, GNC_NE);
    return 0;
}

static void fill_q_u_diag(const GNCNavState *nav, double dt_s, const double u[GNC_NU], double qd[GNC_NU])
{
    if (dt_s <= 0.0) {
        memset(qd, 0, GNC_NU * sizeof(double));
        return;
    }
    double scale = nav->dt_ref / dt_s;
    for (int i = 0; i < GNC_NU; ++i) {
        qd[i] = nav->q_u_diag_ref[i] * scale;
    }
    double f2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    double w2 = u[3] * u[3] + u[4] * u[4] + u[5] * u[5];
    double inv_dt = 1.0 / ((dt_s > 1e-4) ? dt_s : 1e-4);
    if (f2 > 1.0) {
        double da = nav->accel_sf_ma_var * f2 * inv_dt;
        qd[0] += da;
        qd[1] += da;
        qd[2] += da;
    }
    if (w2 > 1e-6) {
        double dg = nav->gyro_sf_ma_var * w2 * inv_dt;
        qd[3] += dg;
        qd[4] += dg;
        qd[5] += dg;
    }
}

/* Add Gamma * diag(q_u) * Gamma^T + diag(q_b) to P using CMSIS-DSP matmul. */
static void add_process_noise(
    double P[GNC_NE * GNC_NE],
    const double gam[GNC_NE * GNC_NU],
    const double q_u_diag[GNC_NU],
    double q_b_bg_dens,
    double q_b_ba_dens,
    double dt_s
)
{
    double q_d[GNC_NE * GNC_NE];
    mat_quad_diag_15(gam, q_u_diag, q_d, GNC_NU);
    mat_add_f64(P, q_d, P, GNC_NE * GNC_NE);
    if (dt_s > 0.0) {
        double dg = q_b_bg_dens * dt_s;
        double da = q_b_ba_dens * dt_s;
        P[9 * GNC_NE + 9] += dg;
        P[10 * GNC_NE + 10] += dg;
        P[11 * GNC_NE + 11] += dg;
        P[12 * GNC_NE + 12] += da;
        P[13 * GNC_NE + 13] += da;
        P[14 * GNC_NE + 14] += da;
    }
}

static void ukf_generate_sigmas(
    const GNCNavState *nav,
    const double chol[GNC_NE * GNC_NE],
    double sigmas[GNC_UKF_NSIG * GNC_NX]
)
{
    memcpy(sigmas, nav->x, GNC_NX * sizeof(double));
    for (int j = 0; j < GNC_NE; ++j) {
        double dx[GNC_NE];
        for (int k = 0; k < GNC_NE; ++k) {
            dx[k] = (k < j) ? 0.0 : (nav->ukf_scale * chol[k * GNC_NE + j]);
        }
        double dq_p[4], dq_m[4];
        gnc_so3_exp(dx + 6, dq_p);
        dq_m[0] = dq_p[0];
        dq_m[1] = -dq_p[1];
        dq_m[2] = -dq_p[2];
        dq_m[3] = -dq_p[3];

        double *sp = sigmas + (1 + j) * GNC_NX;
        double *sm = sigmas + (1 + GNC_NE + j) * GNC_NX;
        for (int k = 0; k < 6; ++k) {
            sp[k] = nav->x[k] + dx[k];
            sm[k] = nav->x[k] - dx[k];
        }
        gnc_quat_mul_norm_pos(nav->x + 6, dq_p, sp + 6);
        gnc_quat_mul_norm_pos(nav->x + 6, dq_m, sm + 6);
        for (int k = 0; k < 6; ++k) {
            sp[10 + k] = nav->x[10 + k] + dx[9 + k];
            sm[10 + k] = nav->x[10 + k] - dx[9 + k];
        }
    }
}

/* ==========================================================================
 * Public Navigation API
 * ========================================================================== */
int gnc_nav_init(
    GNCNavState *nav,
    GNCNavFilterKind kind,
    const double x0_imu[GNC_NX],
    const GNCIMUSpec *imu_spec,
    const GNCGPSSpec *gps_spec,
    double dt_nom_s,
    const double *p0_override
)
{
    memset(nav, 0, sizeof(*nav));
    gnc_default_vehicle_nesc(&nav->vehicle);
    nav->filter_kind = kind;
    nav->imu_spec = *imu_spec;
    nav->gps_spec = *gps_spec;
    nav->dt_ref = dt_nom_s;
    memcpy(nav->x, x0_imu, GNC_NX * sizeof(double));
    gnc_quat_norm_pos(nav->x + 6);

    /* Initialize Rumoca StrapdownINS parameters */
    nav->p_len = INS_P_LEN;
    nav->p_ca_len = (int)ins_phi_gamma_sparsity_in(4)[0];
    memcpy(nav->p_base, RocketModel_Navigation_StrapdownINS_default_p, INS_P_LEN * sizeof(double));
    int s_rgps = RocketModel_Navigation_StrapdownINS_p_slot("r_gps_wrt_imu_b");
    int s_itbg = RocketModel_Navigation_StrapdownINS_p_slot("inv_tau_bg");
    int s_itba = RocketModel_Navigation_StrapdownINS_p_slot("inv_tau_ba");
    int s_qn   = RocketModel_Navigation_StrapdownINS_p_slot("qnorm_gain");
    int s_j2   = RocketModel_Navigation_StrapdownINS_p_slot("gravity_j2_scale");
    nav->p_base[s_rgps + 0] = imu_spec->pos_vrs_m[0] - gps_spec->pos_vrs_m[0];
    nav->p_base[s_rgps + 1] = gps_spec->pos_vrs_m[1] - imu_spec->pos_vrs_m[1];
    nav->p_base[s_rgps + 2] = gps_spec->pos_vrs_m[2] - imu_spec->pos_vrs_m[2];
    nav->p_base[s_itbg] = 1.0 / imu_spec->gyro_bias_tau_s;
    nav->p_base[s_itba] = 1.0 / imu_spec->accel_bias_tau_s;
    nav->p_base[s_qn] = 0.0;
    nav->p_base[s_j2] = 1.0;
    int rc = RocketModel_Navigation_StrapdownINS_init_params(nav->p_base);
    if (rc != 0) {
        return rc;
    }

    static const char *const u_names[GNC_NU] = {
        "f_imu_bx", "f_imu_by", "f_imu_bz", "omega_imu_bx", "omega_imu_by", "omega_imu_bz"
    };
    for (int i = 0; i < GNC_NU; ++i) {
        nav->p_u_slots[i] = RocketModel_Navigation_StrapdownINS_p_slot(u_names[i]);
    }
    nav->y_r_gps_slot = RocketModel_Navigation_StrapdownINS_y_slot("r_gps_eci");
    nav->y_v_gps_slot = RocketModel_Navigation_StrapdownINS_y_slot("v_gps_eci");

    /* Build covariances from LN-200S and TR-2S specs */
    double gyro_arw = (imu_spec->gyro_arw_deg_sqrthr * GNC_DEG2RAD) / 60.0;
    double gyro_br  = (imu_spec->gyro_bias_repeat_deg_hr * GNC_DEG2RAD) / 3600.0;
    double gyro_bi  = (imu_spec->gyro_bias_instab_deg_hr * GNC_DEG2RAD) / 3600.0;
    double accel_vrw = imu_spec->accel_vrw_ug_sqrthz * 1e-6 * GNC_G0_STD;
    double accel_br  = imu_spec->accel_bias_repeat_ug * 1e-6 * GNC_G0_STD;
    double accel_bi  = imu_spec->accel_bias_instab_ug * 1e-6 * GNC_G0_STD;

    if (p0_override != NULL) {
        memcpy(nav->P, p0_override, GNC_NE * GNC_NE * sizeof(double));
    } else {
        double att0 = 0.25 * GNC_DEG2RAD;
        double d[GNC_NE] = {
            4.0, 4.0, 4.0,
            0.04, 0.04, 0.04,
            att0 * att0, att0 * att0, att0 * att0,
            (2.0 * gyro_br) * (2.0 * gyro_br),
            (2.0 * gyro_br) * (2.0 * gyro_br),
            (2.0 * gyro_br) * (2.0 * gyro_br),
            (2.0 * accel_br) * (2.0 * accel_br),
            (2.0 * accel_br) * (2.0 * accel_br),
            (2.0 * accel_br) * (2.0 * accel_br)
        };
        for (int i = 0; i < GNC_NE; ++i) {
            nav->P[i * GNC_NE + i] = d[i];
        }
    }

    double fs = 1.0 / ((dt_nom_s > 1e-6) ? dt_nom_s : 1e-6);
    double sig_a = 3.0 * accel_vrw * sqrt(fs);
    double sig_g = 3.0 * gyro_arw * sqrt(fs);
    nav->q_u_diag_ref[0] = sig_a * sig_a;
    nav->q_u_diag_ref[1] = sig_a * sig_a;
    nav->q_u_diag_ref[2] = sig_a * sig_a;
    nav->q_u_diag_ref[3] = sig_g * sig_g;
    nav->q_u_diag_ref[4] = sig_g * sig_g;
    nav->q_u_diag_ref[5] = sig_g * sig_g;

    nav->q_b_bg_dens = 2.0 * gyro_bi * gyro_bi / imu_spec->gyro_bias_tau_s;
    nav->q_b_ba_dens = 2.0 * accel_bi * accel_bi / imu_spec->accel_bias_tau_s;

    double sf_a = imu_spec->accel_sf_ppm * 1e-6;
    double ma_a = imu_spec->accel_misalign_mrad * 1e-3;
    double sf_g = imu_spec->gyro_sf_ppm * 1e-6;
    double ma_g = imu_spec->gyro_misalign_mrad * 1e-3;
    nav->accel_sf_ma_var = sf_a * sf_a + ma_a * ma_a;
    nav->gyro_sf_ma_var = sf_g * sf_g + ma_g * ma_g;

    double corr_factor = gps_spec->pos_bias_tau_s * gps_spec->rate_hz / 4.0;
    if (corr_factor < 1.0) {
        corr_factor = 1.0;
    }
    double r_pos = gps_spec->pos_noise_m * gps_spec->pos_noise_m
                 + gps_spec->pos_bias_sigma_m * gps_spec->pos_bias_sigma_m * corr_factor;
    double r_vel = (2.0 * gps_spec->vel_noise_mps) * (2.0 * gps_spec->vel_noise_mps);
    nav->r_gps_diag[0] = r_pos;
    nav->r_gps_diag[1] = r_pos;
    nav->r_gps_diag[2] = r_pos;
    nav->r_gps_diag[3] = r_vel;
    nav->r_gps_diag[4] = r_vel;
    nav->r_gps_diag[5] = r_vel;

    /* UKF weights: alpha = 1.0, beta = 2.0, kappa = 1.0 */
    const double n = (double)GNC_NE;
    const double alpha = 1.0, beta = 2.0, kappa = 1.0;
    const double lam = alpha * alpha * (n + kappa) - n;
    nav->ukf_scale = sqrt(n + lam);
    for (int i = 0; i < GNC_UKF_NSIG; ++i) {
        nav->ukf_wm[i] = 0.5 / (n + lam);
        nav->ukf_wc[i] = 0.5 / (n + lam);
    }
    nav->ukf_wm[0] = lam / (n + lam);
    nav->ukf_wc[0] = lam / (n + lam) + (1.0 - alpha * alpha + beta);
    nav->chol_valid = 0;
    return 0;
}

int gnc_nav_predict(GNCNavState *nav, double t_s, double dt_s, const GNCIMUReading *imu)
{
    double u[GNC_NU] = {
        imu->f_meas_b[0], imu->f_meas_b[1], imu->f_meas_b[2],
        imu->omega_meas_b[0], imu->omega_meas_b[1], imu->omega_meas_b[2]
    };
    memcpy(nav->last_u, u, sizeof(u));
    double p_work[INS_P_LEN];
    ins_fill_p_work(nav, u, p_work);

    double q_u_diag[GNC_NU];
    fill_q_u_diag(nav, dt_s, u, q_u_diag);

    if (nav->filter_kind == GNC_FILTER_MEKF) {
        double phi[GNC_NE * GNC_NE];
        double gam[GNC_NE * GNC_NU];
        double x_next[GNC_NX];
        int rc = ins_phi_gamma_c(nav, t_s, dt_s, nav->x, u, phi, gam);
        if (rc != 0) {
            return rc;
        }
        rc = ins_step_rk2(nav, t_s, dt_s, nav->x, p_work, x_next);
        if (rc != 0) {
            return rc;
        }
        memcpy(nav->x, x_next, sizeof(x_next));

        double p_new[GNC_NE * GNC_NE];
        mat_quad_f64(phi, nav->P, p_new, GNC_NE, GNC_NE);
        add_process_noise(p_new, gam, q_u_diag, nav->q_b_bg_dens, nav->q_b_ba_dens, dt_s);
        mat_symmetrize_f64(p_new, GNC_NE);
        memcpy(nav->P, p_new, sizeof(p_new));
        nav->chol_valid = 0;
        return 0;
    }

    /* Manifold UKF (USQUE) */
    if (!nav->chol_valid) {
        if (ensure_psd_with_chol_15(nav->P, nav->chol) != 0) {
            return -2;
        }
        nav->chol_valid = 1;
    }
    double sigmas[GNC_UKF_NSIG * GNC_NX];
    double sigmas_next[GNC_UKF_NSIG * GNC_NX];
    ukf_generate_sigmas(nav, nav->chol, sigmas);

    double x_mean[GNC_NX];
    memset(x_mean, 0, sizeof(x_mean));
    for (int i = 0; i < GNC_UKF_NSIG; ++i) {
        int rc = ins_step_rk2(nav, t_s, dt_s, sigmas + i * GNC_NX, p_work, sigmas_next + i * GNC_NX);
        if (rc != 0) {
            return rc;
        }
        double wmi = nav->ukf_wm[i];
        const double *oi = sigmas_next + i * GNC_NX;
        for (int k = 0; k < 6; ++k) {
            x_mean[k] += wmi * oi[k];
            x_mean[10 + k] += wmi * oi[10 + k];
        }
    }

    /* Iterative SO(3) Karcher mean */
    double q_mean[4];
    memcpy(q_mean, sigmas_next + 6, 4 * sizeof(double));
    gnc_quat_norm_pos(q_mean);
    for (int it = 0; it < 5; ++it) {
        double dth_sum[3] = {0.0, 0.0, 0.0};
        for (int i = 0; i < GNC_UKF_NSIG; ++i) {
            double dth[3];
            gnc_so3_log_rel(sigmas_next + i * GNC_NX + 6, q_mean, dth);
            double wmi = nav->ukf_wm[i];
            dth_sum[0] += wmi * dth[0];
            dth_sum[1] += wmi * dth[1];
            dth_sum[2] += wmi * dth[2];
        }
        double dq[4], q_next[4];
        gnc_so3_exp(dth_sum, dq);
        gnc_quat_mul_norm_pos(q_mean, dq, q_next);
        memcpy(q_mean, q_next, sizeof(q_mean));
        if (dth_sum[0] * dth_sum[0] + dth_sum[1] * dth_sum[1] + dth_sum[2] * dth_sum[2] < 1e-24) {
            break;
        }
    }
    memcpy(x_mean + 6, q_mean, 4 * sizeof(double));

    double p_pred[GNC_NE * GNC_NE];
    memset(p_pred, 0, sizeof(p_pred));
    for (int i = 0; i < GNC_UKF_NSIG; ++i) {
        double di[GNC_NE];
        gnc_boxminus(sigmas_next + i * GNC_NX, x_mean, di);
        double wci = nav->ukf_wc[i];
        for (int r = 0; r < GNC_NE; ++r) {
            double wr = wci * di[r];
            for (int c = r; c < GNC_NE; ++c) {
                p_pred[r * GNC_NE + c] += wr * di[c];
            }
        }
    }
    for (int r = 0; r < GNC_NE; ++r) {
        for (int c = r + 1; c < GNC_NE; ++c) {
            p_pred[c * GNC_NE + r] = p_pred[r * GNC_NE + c];
        }
    }

    double gam[GNC_NE * GNC_NU];
    int rc = ins_phi_gamma_c(nav, t_s, dt_s, x_mean, u, NULL, gam);
    if (rc != 0) {
        return rc;
    }
    add_process_noise(p_pred, gam, q_u_diag, nav->q_b_bg_dens, nav->q_b_ba_dens, dt_s);
    memcpy(nav->x, x_mean, sizeof(x_mean));
    memcpy(nav->P, p_pred, sizeof(p_pred));
    nav->chol_valid = (ensure_psd_with_chol_15(nav->P, nav->chol) == 0);
    return nav->chol_valid ? 0 : -2;
}

int gnc_nav_update_gps(GNCNavState *nav, double t_s, const GNCGPSReading *gps)
{
    if (!gps->valid) {
        return 0;
    }
    double z[GNC_NZ] = {
        gps->r_gps_eci[0], gps->r_gps_eci[1], gps->r_gps_eci[2],
        gps->v_gps_eci[0], gps->v_gps_eci[1], gps->v_gps_eci[2]
    };
    double p_work[INS_P_LEN];
    ins_fill_p_work(nav, nav->last_u, p_work);

    if (nav->filter_kind == GNC_FILTER_MEKF) {
        double z_hat[GNC_NZ];
        int rc = ins_h_gps(nav, t_s, nav->x, p_work, z_hat);
        if (rc != 0) {
            return rc;
        }
        double innov[GNC_NZ];
        for (int i = 0; i < GNC_NZ; ++i) {
            innov[i] = z[i] - z_hat[i];
        }
        double H[GNC_NZ * GNC_NE];
        rc = ins_h_jac_c(nav, t_s, nav->x, nav->last_u, H);
        if (rc != 0) {
            return rc;
        }

        double HT[GNC_NE * GNC_NZ], HP[GNC_NZ * GNC_NE], S[GNC_NZ * GNC_NZ], K[GNC_NE * GNC_NZ];
        mat_trans_f64(H, HT, GNC_NZ, GNC_NE);
        mat_mul_f64(H, nav->P, HP, GNC_NZ, GNC_NE, GNC_NE);
        mat_mul_f64(HP, HT, S, GNC_NZ, GNC_NE, GNC_NZ);
        for (int i = 0; i < GNC_NZ; ++i) {
            S[i * GNC_NZ + i] += nav->r_gps_diag[i];
        }
        if (solve_spd_6x15(S, HP, K) != 0) {
            return -3;
        }

        double dx[GNC_NE];
        mat_vec_15x6(K, innov, dx);
        double x_next[GNC_NX];
        gnc_boxplus(nav->x, dx, x_next);
        memcpy(nav->x, x_next, sizeof(x_next));

        /* Joseph-form covariance update: (I - K H) P (I - K H)^T + K R K^T */
        double KH[GNC_NE * GNC_NE], I_KH[GNC_NE * GNC_NE];
        double P1[GNC_NE * GNC_NE], KRKT[GNC_NE * GNC_NE];
        mat_mul_f64(K, H, KH, GNC_NE, GNC_NZ, GNC_NE);
        for (int i = 0; i < GNC_NE * GNC_NE; ++i) {
            I_KH[i] = -KH[i];
        }
        for (int i = 0; i < GNC_NE; ++i) {
            I_KH[i * GNC_NE + i] += 1.0;
        }
        mat_quad_f64(I_KH, nav->P, P1, GNC_NE, GNC_NE);
        mat_quad_diag_15(K, nav->r_gps_diag, KRKT, GNC_NZ);
        mat_add_f64(P1, KRKT, nav->P, GNC_NE * GNC_NE);
        return ensure_psd_with_chol_15(nav->P, nav->chol);
    }

    /* Manifold UKF GPS update */
    if (!nav->chol_valid) {
        if (ensure_psd_with_chol_15(nav->P, nav->chol) != 0) {
            return -2;
        }
        nav->chol_valid = 1;
    }
    double sigmas[GNC_UKF_NSIG * GNC_NX];
    double z_sigmas[GNC_UKF_NSIG * GNC_NZ];
    double z_mean[GNC_NZ];
    memset(z_mean, 0, sizeof(z_mean));
    ukf_generate_sigmas(nav, nav->chol, sigmas);

    for (int i = 0; i < GNC_UKF_NSIG; ++i) {
        int rc = ins_h_gps(nav, t_s, sigmas + i * GNC_NX, p_work, z_sigmas + i * GNC_NZ);
        if (rc != 0) {
            return rc;
        }
        double wmi = nav->ukf_wm[i];
        for (int k = 0; k < GNC_NZ; ++k) {
            z_mean[k] += wmi * z_sigmas[i * GNC_NZ + k];
        }
    }

    double p_zz[GNC_NZ * GNC_NZ];
    double p_xz[GNC_NE * GNC_NZ];
    memset(p_zz, 0, sizeof(p_zz));
    memset(p_xz, 0, sizeof(p_xz));
    for (int i = 0; i < GNC_UKF_NSIG; ++i) {
        double dz[GNC_NZ];
        double dxi[GNC_NE];
        for (int k = 0; k < GNC_NZ; ++k) {
            dz[k] = z_sigmas[i * GNC_NZ + k] - z_mean[k];
        }
        gnc_boxminus(sigmas + i * GNC_NX, nav->x, dxi);
        double wci = nav->ukf_wc[i];
        for (int r = 0; r < GNC_NZ; ++r) {
            double wr = wci * dz[r];
            for (int c = 0; c < GNC_NZ; ++c) {
                p_zz[r * GNC_NZ + c] += wr * dz[c];
            }
        }
        for (int r = 0; r < GNC_NE; ++r) {
            double wr = wci * dxi[r];
            for (int c = 0; c < GNC_NZ; ++c) {
                p_xz[r * GNC_NZ + c] += wr * dz[c];
            }
        }
    }
    for (int i = 0; i < GNC_NZ; ++i) {
        p_zz[i * GNC_NZ + i] += nav->r_gps_diag[i];
    }

    double p_xz_t[GNC_NZ * GNC_NE], K[GNC_NE * GNC_NZ];
    mat_trans_f64(p_xz, p_xz_t, GNC_NE, GNC_NZ);
    if (solve_spd_6x15(p_zz, p_xz_t, K) != 0) {
        return -3;
    }

    double innov[GNC_NZ], dx[GNC_NE], x_next[GNC_NX];
    for (int i = 0; i < GNC_NZ; ++i) {
        innov[i] = z[i] - z_mean[i];
    }
    mat_vec_15x6(K, innov, dx);
    gnc_boxplus(nav->x, dx, x_next);
    memcpy(nav->x, x_next, sizeof(x_next));

    /* P = P - K * P_zz * K^T via CMSIS-DSP */
    double dP[GNC_NE * GNC_NE], P_new[GNC_NE * GNC_NE];
    mat_quad_f64(K, p_zz, dP, GNC_NE, GNC_NZ);
    mat_sub_f64(nav->P, dP, P_new, GNC_NE, GNC_NE);
    memcpy(nav->P, P_new, sizeof(P_new));
    nav->chol_valid = (ensure_psd_with_chol_15(nav->P, nav->chol) == 0);
    return nav->chol_valid ? 0 : -2;
}

void gnc_nav_cm_state(
    const GNCNavState *nav,
    double mass_kg,
    int staged,
    const double omega_meas_b[3],
    double r_cm[3],
    double v_cm[3],
    double q_hat[4],
    double omega_hat[3]
)
{
    const double *w_raw = (omega_meas_b != NULL) ? omega_meas_b : (nav->last_u + 3);
    omega_hat[0] = w_raw[0] - nav->x[10];
    omega_hat[1] = w_raw[1] - nav->x[11];
    omega_hat[2] = w_raw[2] - nav->x[12];
    memcpy(q_hat, nav->x + 6, 4 * sizeof(double));

    double r_imu_b[3] = {
        gnc_veh_cm_x_vrs_m(&nav->vehicle, mass_kg, staged) - nav->imu_spec.pos_vrs_m[0],
        nav->imu_spec.pos_vrs_m[1],
        nav->imu_spec.pos_vrs_m[2]
    };
    double w_x_r[3] = {
        omega_hat[1] * r_imu_b[2] - omega_hat[2] * r_imu_b[1],
        omega_hat[2] * r_imu_b[0] - omega_hat[0] * r_imu_b[2],
        omega_hat[0] * r_imu_b[1] - omega_hat[1] * r_imu_b[0]
    };
    double dr_eci[3], dv_eci[3];
    gnc_quat_rotate(q_hat, r_imu_b, dr_eci);
    gnc_quat_rotate(q_hat, w_x_r, dv_eci);
    for (int i = 0; i < 3; ++i) {
        r_cm[i] = nav->x[i] - dr_eci[i];
        v_cm[i] = nav->x[3 + i] - dv_eci[i];
    }
}
