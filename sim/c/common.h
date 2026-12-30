/* Shared pure-C99 math, quaternion, and timing helpers for sim/c runners. */
#ifndef SIM_C_COMMON_H
#define SIM_C_COMMON_H

#include <math.h>
#include <time.h>

#include "gnc_params.h"

static inline double sim_now_monotonic_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1.0e-9 * (double)ts.tv_nsec;
}

static inline void sim_mat3_mul(const double A[3][3], const double B[3][3], double C[3][3])
{
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
        }
    }
}

static inline void sim_cross3(const double a[3], const double b[3], double out[3])
{
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

static inline void sim_dcm_to_quat(const double C[3][3], double q[4])
{
    double tr = C[0][0] + C[1][1] + C[2][2];
    if (tr > 0.0) {
        double s = sqrt(tr + 1.0) * 2.0;
        q[0] = 0.25 * s;
        q[1] = (C[2][1] - C[1][2]) / s;
        q[2] = (C[0][2] - C[2][0]) / s;
        q[3] = (C[1][0] - C[0][1]) / s;
    } else if (C[0][0] > C[1][1] && C[0][0] > C[2][2]) {
        double s = sqrt(1.0 + C[0][0] - C[1][1] - C[2][2]) * 2.0;
        q[0] = (C[2][1] - C[1][2]) / s;
        q[1] = 0.25 * s;
        q[2] = (C[0][1] + C[1][0]) / s;
        q[3] = (C[0][2] + C[2][0]) / s;
    } else if (C[1][1] > C[2][2]) {
        double s = sqrt(1.0 + C[1][1] - C[0][0] - C[2][2]) * 2.0;
        q[0] = (C[0][2] - C[2][0]) / s;
        q[1] = (C[0][1] + C[1][0]) / s;
        q[2] = 0.25 * s;
        q[3] = (C[1][2] + C[2][1]) / s;
    } else {
        double s = sqrt(1.0 + C[2][2] - C[0][0] - C[1][1]) * 2.0;
        q[0] = (C[1][0] - C[0][1]) / s;
        q[1] = (C[0][2] + C[2][0]) / s;
        q[2] = (C[1][2] + C[2][1]) / s;
        q[3] = 0.25 * s;
    }
    double n = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (n > 0.0) {
        double inv = 1.0 / n;
        for (int i = 0; i < 4; ++i) {
            q[i] *= inv;
        }
    }
}

static inline void sim_quat_to_dcm(const double q[4], double C[3][3])
{
    double n = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    double inv = (n > 0.0) ? (1.0 / n) : 1.0;
    double w = q[0] * inv, x = q[1] * inv, y = q[2] * inv, z = q[3] * inv;
    C[0][0] = 1.0 - 2.0 * (y * y + z * z);
    C[0][1] = 2.0 * (x * y - w * z);
    C[0][2] = 2.0 * (x * z + w * y);
    C[1][0] = 2.0 * (x * y + w * z);
    C[1][1] = 1.0 - 2.0 * (x * x + z * z);
    C[1][2] = 2.0 * (y * z - w * x);
    C[2][0] = 2.0 * (x * z - w * y);
    C[2][1] = 2.0 * (y * z + w * x);
    C[2][2] = 1.0 - 2.0 * (x * x + y * y);
}

#endif /* SIM_C_COMMON_H */
