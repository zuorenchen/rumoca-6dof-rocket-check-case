#include "gnc_attitude.h"

#include <math.h>
#include <string.h>

#include "gnc_executive.h"
#include "gnc_manifold.h"

static void biquad_set_bypass(GNCBiquad *bq)
{
    bq->b0 = 1.0;
    bq->b1 = 0.0;
    bq->b2 = 0.0;
    bq->a1 = 0.0;
    bq->a2 = 0.0;
    bq->z1 = 0.0;
    bq->z2 = 0.0;
}

static void biquad_design_notch(GNCBiquad *bq, double fs, double f0, double bw, double depth_db)
{
    if (fs <= 0.0 || f0 <= 0.0 || bw <= 0.0 || f0 >= 0.49 * fs) {
        biquad_set_bypass(bq);
        return;
    }
    double w0 = 2.0 * GNC_PI * f0 / fs;
    double q = f0 / bw;
    double alpha = sin(w0) / (2.0 * q);
    double amp = pow(10.0, depth_db / 40.0); /* H(f0) = amp^2 = 10^(depth_db/20) */
    double b0 = 1.0 + alpha * amp;
    double b1 = -2.0 * cos(w0);
    double b2 = 1.0 - alpha * amp;
    double a0 = 1.0 + alpha / amp;
    double a1 = -2.0 * cos(w0);
    double a2 = 1.0 - alpha / amp;
    double inv_a0 = 1.0 / a0;
    bq->b0 = b0 * inv_a0;
    bq->b1 = b1 * inv_a0;
    bq->b2 = b2 * inv_a0;
    bq->a1 = a1 * inv_a0;
    bq->a2 = a2 * inv_a0;
    bq->z1 = 0.0;
    bq->z2 = 0.0;
}

static void biquad_design_lpf2(GNCBiquad *bq, double fs, double fc)
{
    if (fs <= 0.0 || fc <= 0.0 || fc >= 0.49 * fs) {
        biquad_set_bypass(bq);
        return;
    }
    double k = tan(GNC_PI * fc / fs);
    double k2 = k * k;
    double sq2k = sqrt(2.0) * k;
    double norm = 1.0 / (1.0 + sq2k + k2);
    bq->b0 = k2 * norm;
    bq->b1 = 2.0 * bq->b0;
    bq->b2 = bq->b0;
    bq->a1 = 2.0 * (k2 - 1.0) * norm;
    bq->a2 = (1.0 - sq2k + k2) * norm;
    bq->z1 = 0.0;
    bq->z2 = 0.0;
}

static inline double biquad_step(GNCBiquad *bq, double x)
{
    double y = bq->b0 * x + bq->z1;
    bq->z1 = bq->b1 * x - bq->a1 * y + bq->z2;
    bq->z2 = bq->b2 * x - bq->a2 * y;
    return y;
}

void gnc_attitude_reset_filters(GNCAttitudeState *ctrl)
{
    for (int i = 0; i < 2; ++i) {
        ctrl->notch_y[i].z1 = 0.0;
        ctrl->notch_y[i].z2 = 0.0;
        ctrl->notch_z[i].z1 = 0.0;
        ctrl->notch_z[i].z2 = 0.0;
    }
}

void gnc_attitude_init_ex(
    GNCAttitudeState *ctrl,
    const GNCControlGains *gains,
    const GNCVehicleConfig *vehicle,
    const GNCNotchConfig *notch
)
{
    memset(ctrl, 0, sizeof(*ctrl));
    ctrl->gains = *gains;
    if (vehicle != NULL) {
        ctrl->vehicle = *vehicle;
    } else {
        gnc_default_vehicle_nesc(&ctrl->vehicle);
    }
    if (notch != NULL) {
        ctrl->notch = *notch;
    } else {
        ctrl->notch.enabled = 0;
    }
    if (ctrl->notch.enabled) {
        double fs = ctrl->notch.sample_rate_hz;
        biquad_design_notch(&ctrl->notch_y[0], fs, ctrl->notch.f0_hz, ctrl->notch.bw_hz, ctrl->notch.depth_db);
        biquad_design_lpf2(&ctrl->notch_y[1], fs, ctrl->notch.lpf_cutoff_hz);
        ctrl->notch_z[0] = ctrl->notch_y[0];
        ctrl->notch_z[1] = ctrl->notch_y[1];
    } else {
        biquad_set_bypass(&ctrl->notch_y[0]);
        biquad_set_bypass(&ctrl->notch_y[1]);
        biquad_set_bypass(&ctrl->notch_z[0]);
        biquad_set_bypass(&ctrl->notch_z[1]);
    }
    ctrl->max_slew_rad_s = gains->max_slew_deg_s * GNC_DEG2RAD;
    ctrl->max_gimbal_rad = gains->max_gimbal_deg * GNC_DEG2RAD;
}

void gnc_attitude_init(GNCAttitudeState *ctrl, const GNCControlGains *gains)
{
    gnc_attitude_init_ex(ctrl, gains, NULL, NULL);
}

void gnc_attitude_compute(
    GNCAttitudeState *ctrl,
    const double q_hat[4],
    const double omega_hat_b[3],
    const double u_thrust_eci[3],
    double mass_kg,
    int staged,
    double thrust_n,
    int rate_null_only,
    double delta_cmd_rad[2]
)
{
    if (thrust_n <= 0.0) {
        delta_cmd_rad[0] = 0.0;
        delta_cmd_rad[1] = 0.0;
        return;
    }

    double wy_cmd = 0.0;
    double wz_cmd = 0.0;
    if (!rate_null_only) {
        double u_b[3];
        gnc_quat_rotate_inv(q_hat, u_thrust_eci, u_b);
        double e_y = atan2(-u_b[2], u_b[0]);
        double e_z = atan2(u_b[1], u_b[0]);
        double w_max = ctrl->max_slew_rad_s;
        wy_cmd = gnc_clamp(ctrl->gains.kp_rad_s * e_y, -w_max, w_max);
        wz_cmd = gnc_clamp(ctrl->gains.kp_rad_s * e_z, -w_max, w_max);
    }

    double wy_fb = omega_hat_b[1];
    double wz_fb = omega_hat_b[2];
    if (ctrl->notch.enabled) {
        wy_fb = biquad_step(&ctrl->notch_y[1], biquad_step(&ctrl->notch_y[0], wy_fb));
        wz_fb = biquad_step(&ctrl->notch_z[1], biquad_step(&ctrl->notch_z[0], wz_fb));
    }

    double i_yy = gnc_veh_inertia_yy_kgm2(&ctrl->vehicle, mass_kg, staged);
    double l_tvc = gnc_veh_nozzle_lever_arm_m(&ctrl->vehicle, mass_kg, staged);
    double denom = thrust_n * l_tvc;
    if (denom < 1.0) {
        denom = 1.0;
    }
    double scale = (i_yy * ctrl->gains.kd_rad_s) / denom;
    double dy = scale * (wy_cmd - wy_fb);
    double dz = scale * (wz_cmd - wz_fb);
    double lim = ctrl->max_gimbal_rad;
    double mag = hypot(dy, dz);
    if (mag > lim && mag > 0.0) {
        double s = lim / mag;
        dy *= s;
        dz *= s;
    }
    delta_cmd_rad[0] = dy;
    delta_cmd_rad[1] = dz;
}
