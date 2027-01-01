#ifndef ROCKET_GNC_EXECUTIVE_H
#define ROCKET_GNC_EXECUTIVE_H

#include "gnc_types.h"

#ifdef __cplusplus
extern "C" {
#endif

void gnc_default_imu_spec(GNCIMUSpec *spec);
void gnc_default_gps_spec(GNCGPSSpec *spec);
void gnc_default_guidance_config(GNCGuidanceConfig *cfg);
void gnc_default_control_gains(GNCControlGains *gains);
void gnc_default_vehicle_nesc(GNCVehicleConfig *v);
void gnc_default_vehicle_two_stage_lv(GNCVehicleConfig *v);
void gnc_default_notch_config(GNCNotchConfig *notch, double sample_rate_hz);

int gnc_init(
    GNCEngineState *st,
    const double x0_imu[GNC_NX],
    GNCNavFilterKind nav_filter,
    const GNCIMUSpec *imu_spec,
    const GNCGPSSpec *gps_spec,
    const GNCGuidanceConfig *guidance_cfg,
    const GNCControlGains *control_gains,
    double dt_imu_s,
    double ctrl_rate_hz,
    double guid_rate_hz,
    const double *p0_override
);

int gnc_init_ex(
    GNCEngineState *st,
    const double x0_imu[GNC_NX],
    GNCNavFilterKind nav_filter,
    const GNCIMUSpec *imu_spec,
    const GNCGPSSpec *gps_spec,
    const GNCGuidanceConfig *guidance_cfg,
    const GNCControlGains *control_gains,
    const GNCVehicleConfig *vehicle_cfg,
    const GNCNotchConfig *notch_cfg,
    double dt_imu_s,
    double ctrl_rate_hz,
    double guid_rate_hz,
    const double *p0_override
);

int gnc_step(
    GNCEngineState *st,
    double t_s,
    const GNCIMUReading *imu,
    const GNCGPSReading *gps, /* NULL when no GPS sample is available */
    GNCTVCCommand *cmd
);

int gnc_is_staged(const GNCEngineState *st);

#ifdef __cplusplus
}
#endif

#endif /* ROCKET_GNC_EXECUTIVE_H */
