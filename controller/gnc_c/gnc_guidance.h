#ifndef ROCKET_GNC_GUIDANCE_H
#define ROCKET_GNC_GUIDANCE_H

#include "gnc_types.h"

#ifdef __cplusplus
extern "C" {
#endif

void gnc_guidance_init(GNCGuidanceState *g, const GNCGuidanceConfig *cfg);

void gnc_guidance_init_ex(
    GNCGuidanceState *g,
    const GNCGuidanceConfig *cfg,
    const GNCVehicleConfig *vehicle
);

void gnc_predict_kepler_apogee(
    const double r_eci[3],
    const double v_eci[3],
    double *h_apo_m,
    double *time_to_apo_s
);

int gnc_guidance_should_stage(
    const GNCGuidanceState *g,
    double t_s,
    double t_bo1,
    const double r_cm[3],
    const double v_cm[3]
);

double gnc_guidance_compute_throttle(
    const GNCGuidanceState *g,
    double t_s,
    GNCPhase phase,
    double mass_kg
);

void gnc_guidance_compute(
    GNCGuidanceState *g,
    double t_s,
    GNCPhase phase,
    const double r_cm[3],
    const double v_cm[3],
    double mass_kg,
    int has_t_stage,
    double t_stage,
    double u_thrust_eci[3]
);

#ifdef __cplusplus
}
#endif

#endif /* ROCKET_GNC_GUIDANCE_H */
