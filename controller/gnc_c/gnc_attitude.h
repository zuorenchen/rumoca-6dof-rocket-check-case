#ifndef ROCKET_GNC_ATTITUDE_H
#define ROCKET_GNC_ATTITUDE_H

#include "gnc_types.h"

#ifdef __cplusplus
extern "C" {
#endif

void gnc_attitude_init(GNCAttitudeState *ctrl, const GNCControlGains *gains);

void gnc_attitude_init_ex(
    GNCAttitudeState *ctrl,
    const GNCControlGains *gains,
    const GNCVehicleConfig *vehicle,
    const GNCNotchConfig *notch
);

void gnc_attitude_reset_filters(GNCAttitudeState *ctrl);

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
);

#ifdef __cplusplus
}
#endif

#endif /* ROCKET_GNC_ATTITUDE_H */
