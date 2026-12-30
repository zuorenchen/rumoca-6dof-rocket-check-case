#ifndef ROCKET_GNC_TYPES_H
#define ROCKET_GNC_TYPES_H

#ifdef __cplusplus
extern "C" {
#endif

/* ==========================================================================
 * Compile-time flight-software constants (matching RocketModel/Constants.mo
 * and RocketModel/Vehicle/{Propulsion,MassProperties}.mo)
 * ========================================================================== */
#define GNC_PI            3.14159265358979323846
#define GNC_DEG2RAD       (GNC_PI / 180.0)
#define GNC_RAD2DEG       (180.0 / GNC_PI)

#define GNC_RE_WGS84      6378137.0
#define GNC_MU_WGS84      3.986004418e14
#define GNC_OMEGA_E       7.292115e-5
#define GNC_G0_STD        9.80665

#define GNC_S1_M_FULL     314000.0
#define GNC_S1_M_EMPTY    134000.0
#define GNC_S1_IYY_FULL   33501637.473461
#define GNC_S1_IYY_EMPTY  10886636.572139
#define GNC_S1_XCG_FULL   16.918790
#define GNC_S1_XCG_EMPTY  9.421642
#define GNC_S1_THRUST_N   17000000.0
#define GNC_S1_ISP_S      360.0
#define GNC_S1_MDOT_KG_S  (GNC_S1_THRUST_N / (GNC_S1_ISP_S * GNC_G0_STD))
#define GNC_S1_BURN_S     ((GNC_S1_M_FULL - GNC_S1_M_EMPTY) / GNC_S1_MDOT_KG_S)
#define GNC_S1_XNOZ_VRS_M 35.0

#define GNC_S2_M_FULL     99000.0
#define GNC_S2_M_EMPTY    19000.0
#define GNC_S2_IYY_FULL   941063.762626
#define GNC_S2_IYY_EMPTY  212384.868421
#define GNC_S2_XCG_FULL   4.797980
#define GNC_S2_XCG_EMPTY  3.947368
#define GNC_S2_THRUST_N   5000000.0
#define GNC_S2_ISP_S      390.0
#define GNC_S2_MDOT_KG_S  (GNC_S2_THRUST_N / (GNC_S2_ISP_S * GNC_G0_STD))
#define GNC_S2_BURN_S     ((GNC_S2_M_FULL - GNC_S2_M_EMPTY) / GNC_S2_MDOT_KG_S)
#define GNC_S2_XNOZ_VRS_M 10.0

#define GNC_NX            16   /* Nominal INS state: [r(3), v(3), q(4), bg(3), ba(3)] */
#define GNC_NE            15   /* Error state:       [dr(3), dv(3), dtheta(3), dbg(3), dba(3)] */
#define GNC_NU            6    /* IMU input:         [f_b(3), omega_b(3)] */
#define GNC_NZ            6    /* GPS measurement:   [r_eci(3), v_eci(3)] */
#define GNC_UKF_NSIG      31   /* 2 * GNC_NE + 1 */

#define GNC_INS_P_MAX     64   /* >= RUMOCA_ROCKETMODEL_NAVIGATION_STRAPDOWNINS_P_LEN */
#define GNC_INS_CA_P_MAX  32   /* >= StrapdownINS_casadi N_P */

typedef enum {
    GNC_PHASE_S1_BURN = 0,
    GNC_PHASE_COAST   = 1,
    GNC_PHASE_S2_BURN = 2,
    GNC_PHASE_ORBIT   = 3
} GNCPhase;

typedef enum {
    GNC_FILTER_MEKF = 0,
    GNC_FILTER_UKF  = 1
} GNCNavFilterKind;

typedef struct {
    double pos_vrs_m[3];
    double rate_hz;
    double gyro_arw_deg_sqrthr;
    double gyro_bias_repeat_deg_hr;
    double gyro_bias_instab_deg_hr;
    double gyro_bias_tau_s;
    double gyro_sf_ppm;
    double gyro_misalign_mrad;
    double accel_vrw_ug_sqrthz;
    double accel_bias_repeat_ug;
    double accel_bias_instab_ug;
    double accel_bias_tau_s;
    double accel_sf_ppm;
    double accel_misalign_mrad;
} GNCIMUSpec;

typedef struct {
    double pos_vrs_m[3];
    double rate_hz;
    double pos_noise_m;
    double pos_bias_sigma_m;
    double pos_bias_tau_s;
    double vel_noise_mps;
    double latency_s;
} GNCGPSSpec;

typedef struct {
    double t_s;
    double f_meas_b[3];
    double omega_meas_b[3];
    int    saturated_accel;
    int    saturated_gyro;
} GNCIMUReading;

typedef struct {
    double t_s;
    double r_gps_eci[3];
    double v_gps_eci[3];
    int    valid;
} GNCGPSReading;

typedef struct {
    double target_alt_m;
    double vertical_rise_s;
    double kick_end_s;
    double kick_bias_deg;
    double s1_hold_before_bo_s;
    double s1_apogee_trim_gain_deg_per_km;
    double s1_apogee_trim_max_deg;
    double peg_freeze_tgo_s;
    double max_gems_yaw_deg;
    int    has_coast_trigger_override;
    double coast_trigger_override_s;
} GNCGuidanceConfig;

typedef struct {
    double kp_rad_s;
    double kd_rad_s;
    double max_slew_deg_s;
    double max_gimbal_deg;
} GNCControlGains;

typedef struct {
    double stage1_cmd;
    double stage2_cmd;
    double staged_cmd;
    double delta_cmd_rad[2];
    int    phase;
    double u_thrust_eci[3];
    double psi_gems_rad;
} GNCTVCCommand;

typedef struct {
    GNCNavFilterKind filter_kind;
    GNCIMUSpec imu_spec;
    GNCGPSSpec gps_spec;
    double x[GNC_NX];
    double P[GNC_NE * GNC_NE];
    double chol[GNC_NE * GNC_NE];
    int    chol_valid;
    double last_u[GNC_NU];
    double q_u_diag_ref[GNC_NU];
    double q_b_bg_dens;
    double q_b_ba_dens;
    double r_gps_diag[GNC_NZ];
    double dt_ref;
    double accel_sf_ma_var;
    double gyro_sf_ma_var;
    /* Rumoca StrapdownINS runtime parameters & cached slots */
    double p_base[GNC_INS_P_MAX];
    int    p_len;
    int    p_ca_len;
    int    p_u_slots[GNC_NU];
    int    y_r_gps_slot;
    int    y_v_gps_slot;
    /* UKF parameters */
    double ukf_scale;
    double ukf_wm[GNC_UKF_NSIG];
    double ukf_wc[GNC_UKF_NSIG];
} GNCNavState;

typedef struct {
    GNCGuidanceConfig cfg;
    double r_target;
    double v_circ_target;
    double nominal_dt_pre_s;
    double last_u_r;
    double last_psi;
    double gems_sign;
    int    has_s2_hold_u_eci;
    double s2_hold_u_eci[3];
    int    rate_null_mode;
    double psi_gems_rad;
} GNCGuidanceState;

typedef struct {
    GNCControlGains gains;
    double max_slew_rad_s;
    double max_gimbal_rad;
} GNCAttitudeState;

typedef struct {
    GNCNavState      nav;
    GNCGuidanceState guidance;
    GNCAttitudeState control;

    GNCPhase phase;
    int      has_t_bo1;
    double   t_bo1;
    int      has_t_stage;
    double   t_stage;
    int      has_t_bo2;
    double   t_bo2;
    double   m_hat;
    double   burnout_timer;

    double   ctrl_period;
    double   guid_period;
    double   last_ctrl_t;
    double   last_guid_t;
    double   u_t_cmd[3];
    double   delta_cmd[2];
    int      has_last_t;
    double   last_t;
} GNCEngineState;

/* Inline vehicle property helpers matching RocketModel/Vehicle/MassProperties.mo */
static inline double gnc_clamp(double x, double lo, double hi)
{
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static inline double gnc_cm_x_vrs_m(double mass_kg, int staged)
{
    if (staged) {
        double f = gnc_clamp((mass_kg - GNC_S2_M_EMPTY) / (GNC_S2_M_FULL - GNC_S2_M_EMPTY), 0.0, 1.0);
        return GNC_S2_XCG_EMPTY + (GNC_S2_XCG_FULL - GNC_S2_XCG_EMPTY) * f;
    }
    double f = gnc_clamp((mass_kg - GNC_S1_M_EMPTY) / (GNC_S1_M_FULL - GNC_S1_M_EMPTY), 0.0, 1.0);
    return GNC_S1_XCG_EMPTY + (GNC_S1_XCG_FULL - GNC_S1_XCG_EMPTY) * f;
}

static inline double gnc_inertia_yy_kgm2(double mass_kg, int staged)
{
    if (staged) {
        double f = gnc_clamp((mass_kg - GNC_S2_M_EMPTY) / (GNC_S2_M_FULL - GNC_S2_M_EMPTY), 0.0, 1.0);
        return GNC_S2_IYY_EMPTY + (GNC_S2_IYY_FULL - GNC_S2_IYY_EMPTY) * f;
    }
    double f = gnc_clamp((mass_kg - GNC_S1_M_EMPTY) / (GNC_S1_M_FULL - GNC_S1_M_EMPTY), 0.0, 1.0);
    return GNC_S1_IYY_EMPTY + (GNC_S1_IYY_FULL - GNC_S1_IYY_EMPTY) * f;
}

static inline double gnc_nozzle_lever_arm_m(double mass_kg, int staged)
{
    double x_noz = staged ? GNC_S2_XNOZ_VRS_M : GNC_S1_XNOZ_VRS_M;
    return x_noz - gnc_cm_x_vrs_m(mass_kg, staged);
}

#ifdef __cplusplus
}
#endif

#endif /* ROCKET_GNC_TYPES_H */
