#ifndef ROCKET_GNC_NAV_H
#define ROCKET_GNC_NAV_H

#include "gnc_types.h"

#ifdef __cplusplus
extern "C" {
#endif

int gnc_nav_init(
    GNCNavState *nav,
    GNCNavFilterKind kind,
    const double x0_imu[GNC_NX],
    const GNCIMUSpec *imu_spec,
    const GNCGPSSpec *gps_spec,
    double dt_nom_s,
    const double *p0_override /* NULL uses default LN-200S/TR-2S P0 */
);

int gnc_nav_predict(GNCNavState *nav, double t_s, double dt_s, const GNCIMUReading *imu);
int gnc_nav_update_gps(GNCNavState *nav, double t_s, const GNCGPSReading *gps);

void gnc_nav_cm_state(
    const GNCNavState *nav,
    double mass_kg,
    int staged,
    const double omega_meas_b[3],
    double r_cm[3],
    double v_cm[3],
    double q_hat[4],
    double omega_hat[3]
);

#ifdef __cplusplus
}
#endif

#endif /* ROCKET_GNC_NAV_H */
