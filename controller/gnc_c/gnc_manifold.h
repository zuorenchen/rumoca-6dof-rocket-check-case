#ifndef ROCKET_GNC_MANIFOLD_H
#define ROCKET_GNC_MANIFOLD_H

#include "gnc_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Quaternion/SO(3) helpers built on MartinWeigel/Quaternion (ISC license). */
void gnc_quat_norm_pos(double q[4]);
void gnc_quat_mul_norm_pos(const double q1[4], const double q2[4], double out[4]);
void gnc_quat_rotate(const double q_ib[4], const double v_b[3], double v_eci[3]);
void gnc_quat_rotate_inv(const double q_ib[4], const double v_eci[3], double v_b[3]);
void gnc_so3_exp(const double theta[3], double dq[4]);
void gnc_so3_log_rel(const double q[4], const double q_ref[4], double dtheta[3]);
void gnc_boxplus(const double x[GNC_NX], const double dx[GNC_NE], double out[GNC_NX]);
void gnc_boxminus(const double x1[GNC_NX], const double x2[GNC_NX], double out[GNC_NE]);

void gnc_initial_imu_state_from_cm(
    const double r_cm0[3],
    const double v_cm0[3],
    const double q_ib0[4],
    const double omega_b0[3],
    double mass_kg,
    const double imu_pos_vrs_m[3],
    double x0_imu[GNC_NX]
);

#ifdef __cplusplus
}
#endif

#endif /* ROCKET_GNC_MANIFOLD_H */
