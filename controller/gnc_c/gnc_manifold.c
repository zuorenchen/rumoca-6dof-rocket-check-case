#include "gnc_manifold.h"

#include <math.h>
#include <string.h>

#include "Quaternion.h"

static inline Quaternion to_q(const double a[4])
{
    Quaternion q;
    q.w = a[0];
    q.v[0] = a[1];
    q.v[1] = a[2];
    q.v[2] = a[3];
    return q;
}

static inline void from_q(const Quaternion *q, double out[4])
{
    out[0] = q->w;
    out[1] = q->v[0];
    out[2] = q->v[1];
    out[3] = q->v[2];
}

void gnc_quat_norm_pos(double q[4])
{
    Quaternion qq = to_q(q);
    double n = Quaternion_norm(&qq);
    if (n < 1e-15) {
        q[0] = 1.0;
        q[1] = 0.0;
        q[2] = 0.0;
        q[3] = 0.0;
        return;
    }
    Quaternion qn;
    Quaternion_normalize(&qq, &qn);
    if (qn.w < 0.0) {
        qn.w = -qn.w;
        qn.v[0] = -qn.v[0];
        qn.v[1] = -qn.v[1];
        qn.v[2] = -qn.v[2];
    }
    from_q(&qn, q);
}

void gnc_quat_mul_norm_pos(const double q1[4], const double q2[4], double out[4])
{
    Quaternion a = to_q(q1);
    Quaternion b = to_q(q2);
    Quaternion prod;
    Quaternion_multiply(&a, &b, &prod);
    from_q(&prod, out);
    gnc_quat_norm_pos(out);
}

void gnc_quat_rotate(const double q_ib[4], const double v_b[3], double v_eci[3])
{
    Quaternion q = to_q(q_ib);
    double vin[3] = {v_b[0], v_b[1], v_b[2]};
    Quaternion_rotate(&q, vin, v_eci);
}

void gnc_quat_rotate_inv(const double q_ib[4], const double v_eci[3], double v_b[3])
{
    Quaternion q = to_q(q_ib);
    Quaternion qc;
    Quaternion_conjugate(&q, &qc);
    double vin[3] = {v_eci[0], v_eci[1], v_eci[2]};
    Quaternion_rotate(&qc, vin, v_b);
}

void gnc_so3_exp(const double theta[3], double dq[4])
{
    double tx = theta[0], ty = theta[1], tz = theta[2];
    double ang = sqrt(tx * tx + ty * ty + tz * tz);
    if (ang < 1e-10) {
        double hx = 0.5 * tx, hy = 0.5 * ty, hz = 0.5 * tz;
        double inv = 1.0 / sqrt(1.0 + hx * hx + hy * hy + hz * hz);
        dq[0] = inv;
        dq[1] = hx * inv;
        dq[2] = hy * inv;
        dq[3] = hz * inv;
    } else {
        double axis[3] = {tx / ang, ty / ang, tz / ang};
        Quaternion q;
        Quaternion_fromAxisAngle(axis, ang, &q);
        from_q(&q, dq);
    }
}

void gnc_so3_log_rel(const double q[4], const double q_ref[4], double dtheta[3])
{
    Quaternion qr = to_q(q_ref);
    Quaternion qv = to_q(q);
    Quaternion qr_conj, dq;
    Quaternion_conjugate(&qr, &qr_conj);
    Quaternion_multiply(&qr_conj, &qv, &dq);
    double qarr[4];
    from_q(&dq, qarr);
    if (qarr[0] < 0.0) {
        qarr[0] = -qarr[0];
        qarr[1] = -qarr[1];
        qarr[2] = -qarr[2];
        qarr[3] = -qarr[3];
    }
    double vn = sqrt(qarr[1] * qarr[1] + qarr[2] * qarr[2] + qarr[3] * qarr[3]);
    double scale = (vn < 1e-12) ? 2.0 : (2.0 * atan2(vn, qarr[0]) / vn);
    dtheta[0] = qarr[1] * scale;
    dtheta[1] = qarr[2] * scale;
    dtheta[2] = qarr[3] * scale;
}

void gnc_boxplus(const double x[GNC_NX], const double dx[GNC_NE], double out[GNC_NX])
{
    for (int i = 0; i < 6; ++i) {
        out[i] = x[i] + dx[i];
    }
    double dq[4];
    gnc_so3_exp(dx + 6, dq);
    gnc_quat_mul_norm_pos(x + 6, dq, out + 6);
    for (int i = 0; i < 6; ++i) {
        out[10 + i] = x[10 + i] + dx[9 + i];
    }
}

void gnc_boxminus(const double x1[GNC_NX], const double x2[GNC_NX], double out[GNC_NE])
{
    for (int i = 0; i < 6; ++i) {
        out[i] = x1[i] - x2[i];
    }
    gnc_so3_log_rel(x1 + 6, x2 + 6, out + 6);
    for (int i = 0; i < 6; ++i) {
        out[9 + i] = x1[10 + i] - x2[10 + i];
    }
}

void gnc_initial_imu_state_from_cm(
    const double r_cm0[3],
    const double v_cm0[3],
    const double q_ib0[4],
    const double omega_b0[3],
    double mass_kg,
    const double imu_pos_vrs_m[3],
    double x0_imu[GNC_NX]
)
{
    double r_imu_b[3] = {
        gnc_cm_x_vrs_m(mass_kg, 0) - imu_pos_vrs_m[0],
        imu_pos_vrs_m[1],
        imu_pos_vrs_m[2]
    };
    double w_x_r[3] = {
        omega_b0[1] * r_imu_b[2] - omega_b0[2] * r_imu_b[1],
        omega_b0[2] * r_imu_b[0] - omega_b0[0] * r_imu_b[2],
        omega_b0[0] * r_imu_b[1] - omega_b0[1] * r_imu_b[0]
    };
    double dr_eci[3], dv_eci[3];
    gnc_quat_rotate(q_ib0, r_imu_b, dr_eci);
    gnc_quat_rotate(q_ib0, w_x_r, dv_eci);
    for (int i = 0; i < 3; ++i) {
        x0_imu[i] = r_cm0[i] + dr_eci[i];
        x0_imu[3 + i] = v_cm0[i] + dv_eci[i];
    }
    memcpy(x0_imu + 6, q_ib0, 4 * sizeof(double));
    gnc_quat_norm_pos(x0_imu + 6);
    memset(x0_imu + 10, 0, 6 * sizeof(double));
}
