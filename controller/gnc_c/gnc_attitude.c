#include "gnc_attitude.h"

#include <math.h>

#include "gnc_manifold.h"

void gnc_attitude_init(GNCAttitudeState *ctrl, const GNCControlGains *gains)
{
    ctrl->gains = *gains;
    ctrl->max_slew_rad_s = gains->max_slew_deg_s * GNC_DEG2RAD;
    ctrl->max_gimbal_rad = gains->max_gimbal_deg * GNC_DEG2RAD;
}

void gnc_attitude_compute(
    const GNCAttitudeState *ctrl,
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

    double i_yy = gnc_inertia_yy_kgm2(mass_kg, staged);
    double l_tvc = gnc_nozzle_lever_arm_m(mass_kg, staged);
    double denom = thrust_n * l_tvc;
    if (denom < 1.0) {
        denom = 1.0;
    }
    double scale = (i_yy * ctrl->gains.kd_rad_s) / denom;
    double dy = scale * (wy_cmd - omega_hat_b[1]);
    double dz = scale * (wz_cmd - omega_hat_b[2]);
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
