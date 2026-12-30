/* Generic header-only Dormand-Prince 5(4) FSAL adaptive ODE stepper in pure C99.
 * Thread-safe: no mutable global state; caller supplies stack/workspace buffers.
 */
#ifndef SIM_C_DOPRI5_H
#define SIM_C_DOPRI5_H

#include <math.h>
#include <stddef.h>

typedef int (*dopri5_rhs_fn)(double t, const double *x, void *ctx, double *dx_out);

/* Single Dormand-Prince 5(4) FSAL trial step from (t, x, k1) with step h.
 * Writes x_next (5th-order solution), k7 (FSAL derivative at t+h, x_next),
 * and x_err (5th-4th order local error estimate). All arrays have length n.
 */
static inline int dopri5_step_n(
    int n,
    double t,
    double h,
    const double *x,
    const double *k1,
    dopri5_rhs_fn rhs,
    void *ctx,
    double *xt,
    double *k2,
    double *k3,
    double *k4,
    double *k5,
    double *k6,
    double *x_next,
    double *k7,
    double *x_err)
{
    int rc;

    for (int i = 0; i < n; ++i)
        xt[i] = x[i] + h * (0.2 * k1[i]);
    if ((rc = rhs(t + 0.2 * h, xt, ctx, k2)) != 0)
        return rc;

    for (int i = 0; i < n; ++i)
        xt[i] = x[i] + h * ((3.0 / 40.0) * k1[i] + (9.0 / 40.0) * k2[i]);
    if ((rc = rhs(t + 0.3 * h, xt, ctx, k3)) != 0)
        return rc;

    for (int i = 0; i < n; ++i)
        xt[i] = x[i] + h * ((44.0 / 45.0) * k1[i] - (56.0 / 15.0) * k2[i] + (32.0 / 9.0) * k3[i]);
    if ((rc = rhs(t + 0.8 * h, xt, ctx, k4)) != 0)
        return rc;

    for (int i = 0; i < n; ++i)
        xt[i] = x[i] + h * (
            (19372.0 / 6561.0) * k1[i]
            - (25360.0 / 2187.0) * k2[i]
            + (64448.0 / 6561.0) * k3[i]
            - (212.0 / 729.0) * k4[i]);
    if ((rc = rhs(t + (8.0 / 9.0) * h, xt, ctx, k5)) != 0)
        return rc;

    for (int i = 0; i < n; ++i)
        xt[i] = x[i] + h * (
            (9017.0 / 3168.0) * k1[i]
            - (355.0 / 33.0) * k2[i]
            + (46732.0 / 5247.0) * k3[i]
            + (49.0 / 176.0) * k4[i]
            - (5103.0 / 18656.0) * k5[i]);
    if ((rc = rhs(t + h, xt, ctx, k6)) != 0)
        return rc;

    for (int i = 0; i < n; ++i)
        x_next[i] = x[i] + h * (
            (35.0 / 384.0) * k1[i]
            + (500.0 / 1113.0) * k3[i]
            + (125.0 / 192.0) * k4[i]
            - (2187.0 / 6784.0) * k5[i]
            + (11.0 / 84.0) * k6[i]);
    if ((rc = rhs(t + h, x_next, ctx, k7)) != 0)
        return rc;

    static const double e1 =  71.0 / 57600.0;
    static const double e3 = -71.0 / 16695.0;
    static const double e4 =  71.0 / 1920.0;
    static const double e5 = -17253.0 / 339200.0;
    static const double e6 =  22.0 / 525.0;
    static const double e7 = -1.0 / 40.0;
    for (int i = 0; i < n; ++i) {
        x_err[i] = h * (e1 * k1[i] + e3 * k3[i] + e4 * k4[i] + e5 * k5[i] + e6 * k6[i] + e7 * k7[i]);
    }
    return 0;
}

static inline double dopri5_error_norm(
    int n, const double *x, const double *x_next, const double *x_err, double rtol, double atol)
{
    double err_sq = 0.0;
    for (int i = 0; i < n; ++i) {
        double sc = atol + rtol * fmax(fabs(x[i]), fabs(x_next[i]));
        double r = x_err[i] / sc;
        err_sq += r * r;
    }
    return sqrt(err_sq / (double)n);
}

static inline double dopri5_step_factor_accept(double err)
{
    double factor = (err == 0.0) ? 5.0 : (0.9 * pow(err, -0.2));
    if (factor < 0.2) factor = 0.2;
    if (factor > 5.0) factor = 5.0;
    return factor;
}

static inline double dopri5_step_factor_reject(double err)
{
    double factor = 0.9 * pow(err, -0.25);
    if (factor < 0.2) factor = 0.2;
    if (factor > 0.8) factor = 0.8;
    return factor;
}

#endif /* SIM_C_DOPRI5_H */
