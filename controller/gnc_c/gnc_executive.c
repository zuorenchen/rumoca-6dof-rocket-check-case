#include "gnc_executive.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

#include "gnc_attitude.h"
#include "gnc_guidance.h"
#include "gnc_nav.h"

void gnc_default_imu_spec(GNCIMUSpec *spec)
{
    memset(spec, 0, sizeof(*spec));
    spec->pos_vrs_m[0] = 1.5;
    spec->pos_vrs_m[1] = 0.0;
    spec->pos_vrs_m[2] = 0.0;
    spec->rate_hz = 200.0;
    spec->gyro_arw_deg_sqrthr = 0.07;
    spec->gyro_bias_repeat_deg_hr = 1.0;
    spec->gyro_bias_instab_deg_hr = 0.15;
    spec->gyro_bias_tau_s = 3600.0;
    spec->gyro_sf_ppm = 100.0;
    spec->gyro_misalign_mrad = 0.1;
    spec->accel_vrw_ug_sqrthz = 35.0;
    spec->accel_bias_repeat_ug = 300.0;
    spec->accel_bias_instab_ug = 50.0;
    spec->accel_bias_tau_s = 3600.0;
    spec->accel_sf_ppm = 300.0;
    spec->accel_misalign_mrad = 0.1;
}

void gnc_default_gps_spec(GNCGPSSpec *spec)
{
    memset(spec, 0, sizeof(*spec));
    spec->pos_vrs_m[0] = 1.0;
    spec->pos_vrs_m[1] = 0.0;
    spec->pos_vrs_m[2] = -1.5;
    spec->rate_hz = 5.0;
    spec->pos_noise_m = 1.5;
    spec->pos_bias_sigma_m = 1.0;
    spec->pos_bias_tau_s = 60.0;
    spec->vel_noise_mps = 0.05;
    spec->latency_s = 0.0;
}

void gnc_default_guidance_config(GNCGuidanceConfig *cfg)
{
    memset(cfg, 0, sizeof(*cfg));
    cfg->target_alt_m = 370000.0;
    cfg->vertical_rise_s = 2.0;
    cfg->kick_end_s = 12.0;
    cfg->kick_bias_deg = 19.5;
    cfg->s1_hold_before_bo_s = 2.0;
    cfg->s1_apogee_trim_gain_deg_per_km = 0.0;
    cfg->s1_apogee_trim_max_deg = 3.0;
    cfg->peg_freeze_tgo_s = 1.5;
    cfg->max_gems_yaw_deg = 45.0;
    cfg->has_coast_trigger_override = 0;
    cfg->coast_trigger_override_s = 0.0;
}

void gnc_default_control_gains(GNCControlGains *gains)
{
    gains->kp_rad_s = 1.8;
    gains->kd_rad_s = 5.0;
    gains->max_slew_deg_s = 50.0;
    gains->max_gimbal_deg = 15.0;
}

void gnc_default_vehicle_nesc(GNCVehicleConfig *v)
{
    memset(v, 0, sizeof(*v));
    v->is_liquid = 0;
    v->coast_s = GNC_COAST_DURATION_S;
    v->min_throttle = 1.0;
    v->max_axial_g = 0.0;
    v->max_q_throttle = 1.0;
    v->max_q_start_s = 0.0;
    v->max_q_end_s = 0.0;

    v->s1_m_full = GNC_S1_M_FULL;
    v->s1_m_empty = GNC_S1_M_EMPTY;
    v->s1_iyy_full = GNC_S1_IYY_FULL;
    v->s1_iyy_empty = GNC_S1_IYY_EMPTY;
    v->s1_xcg_full = GNC_S1_XCG_FULL;
    v->s1_xcg_empty = GNC_S1_XCG_EMPTY;
    v->s1_thrust_n = GNC_S1_THRUST_N;
    v->s1_isp_s = GNC_S1_ISP_S;
    v->s1_mdot_kg_s = GNC_S1_MDOT_KG_S;
    v->s1_burn_s = GNC_S1_BURN_S;
    v->s1_x_noz_vrs_m = GNC_S1_XNOZ_VRS_M;
    v->s1_nozzle_area_m2 = 0.0;

    v->s2_m_full = GNC_S2_M_FULL;
    v->s2_m_empty = GNC_S2_M_EMPTY;
    v->s2_iyy_full = GNC_S2_IYY_FULL;
    v->s2_iyy_empty = GNC_S2_IYY_EMPTY;
    v->s2_xcg_full = GNC_S2_XCG_FULL;
    v->s2_xcg_empty = GNC_S2_XCG_EMPTY;
    v->s2_thrust_n = GNC_S2_THRUST_N;
    v->s2_isp_s = GNC_S2_ISP_S;
    v->s2_mdot_kg_s = GNC_S2_MDOT_KG_S;
    v->s2_burn_s = GNC_S2_BURN_S;
    v->s2_x_noz_vrs_m = GNC_S2_XNOZ_VRS_M;
    v->s2_nozzle_area_m2 = 0.0;
}

void gnc_default_vehicle_two_stage_lv(GNCVehicleConfig *v)
{
    memset(v, 0, sizeof(*v));
    v->is_liquid = 1;
    v->coast_s = GNC_TS_COAST_S;
    v->min_throttle = GNC_TS_MIN_THROTTLE;
    v->max_axial_g = GNC_TS_MAX_AXIAL_G;
    v->max_q_throttle = GNC_TS_MAX_Q_THROTTLE;
    v->max_q_start_s = GNC_TS_MAX_Q_START_S;
    v->max_q_end_s = GNC_TS_MAX_Q_END_S;

    v->s1_m_full = GNC_TS_S1_M_FULL;
    v->s1_m_empty = GNC_TS_S1_M_EMPTY;
    v->s1_iyy_full = GNC_TS_S1_IYY_FULL;
    v->s1_iyy_empty = GNC_TS_S1_IYY_EMPTY;
    v->s1_xcg_full = GNC_TS_S1_XCG_FULL;
    v->s1_xcg_empty = GNC_TS_S1_XCG_EMPTY;
    v->s1_thrust_n = GNC_TS_S1_THRUST_N;
    v->s1_isp_s = GNC_TS_S1_ISP_S;
    v->s1_mdot_kg_s = GNC_TS_S1_MDOT_KG_S;
    v->s1_burn_s = GNC_TS_S1_BURN_S;
    v->s1_x_noz_vrs_m = GNC_TS_S1_XNOZ_VRS_M;
    v->s1_nozzle_area_m2 = GNC_TS_S1_NOZ_AREA_M2;

    v->s2_m_full = GNC_TS_S2_M_FULL;
    v->s2_m_empty = GNC_TS_S2_M_EMPTY;
    v->s2_iyy_full = GNC_TS_S2_IYY_FULL;
    v->s2_iyy_empty = GNC_TS_S2_IYY_EMPTY;
    v->s2_xcg_full = GNC_TS_S2_XCG_FULL;
    v->s2_xcg_empty = GNC_TS_S2_XCG_EMPTY;
    v->s2_thrust_n = GNC_TS_S2_THRUST_N;
    v->s2_isp_s = GNC_TS_S2_ISP_S;
    v->s2_mdot_kg_s = GNC_TS_S2_MDOT_KG_S;
    v->s2_burn_s = GNC_TS_S2_BURN_S;
    v->s2_x_noz_vrs_m = GNC_TS_S2_XNOZ_VRS_M;
    v->s2_nozzle_area_m2 = 0.0;
}

void gnc_default_notch_config(GNCNotchConfig *notch, double sample_rate_hz)
{
    memset(notch, 0, sizeof(*notch));
    notch->enabled = 1;
    notch->f0_hz = GNC_TS_NOTCH_F0_HZ;
    notch->bw_hz = GNC_TS_NOTCH_BW_HZ;
    notch->depth_db = GNC_TS_NOTCH_DEPTH_DB;
    notch->lpf_cutoff_hz = GNC_TS_LPF_CUTOFF_HZ;
    notch->sample_rate_hz = sample_rate_hz;
}

int gnc_is_staged(const GNCEngineState *st)
{
    return (st->phase == GNC_PHASE_S2_BURN || st->phase == GNC_PHASE_ORBIT) ? 1 : 0;
}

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
)
{
    if (st == NULL || x0_imu == NULL) {
        return -1;
    }
    if (nav_filter != GNC_FILTER_MEKF && nav_filter != GNC_FILTER_UKF) {
        return -2;
    }
    memset(st, 0, sizeof(*st));

    GNCIMUSpec imu_def;
    GNCGPSSpec gps_def;
    GNCGuidanceConfig guid_def;
    GNCControlGains ctrl_def;
    GNCVehicleConfig veh_def;
    if (imu_spec == NULL) {
        gnc_default_imu_spec(&imu_def);
        imu_spec = &imu_def;
    }
    if (gps_spec == NULL) {
        gnc_default_gps_spec(&gps_def);
        gps_spec = &gps_def;
    }
    if (guidance_cfg == NULL) {
        gnc_default_guidance_config(&guid_def);
        guidance_cfg = &guid_def;
    }
    if (control_gains == NULL) {
        gnc_default_control_gains(&ctrl_def);
        control_gains = &ctrl_def;
    }
    if (vehicle_cfg == NULL) {
        gnc_default_vehicle_nesc(&veh_def);
        vehicle_cfg = &veh_def;
    }

    int rc = gnc_nav_init(&st->nav, nav_filter, x0_imu, imu_spec, gps_spec, dt_imu_s, p0_override);
    if (rc != 0) {
        return rc;
    }
    st->vehicle = *vehicle_cfg;
    st->nav.vehicle = *vehicle_cfg;
    gnc_guidance_init_ex(&st->guidance, guidance_cfg, vehicle_cfg);
    gnc_attitude_init_ex(&st->control, control_gains, vehicle_cfg, notch_cfg);

    st->phase = GNC_PHASE_S1_BURN;
    st->has_t_bo1 = 0;
    st->has_t_stage = 0;
    st->has_t_bo2 = 0;
    st->m_hat = vehicle_cfg->s1_m_full;
    st->burnout_timer = 0.0;
    st->throttle_cmd = 1.0;

    st->ctrl_period = 1.0 / ctrl_rate_hz;
    st->guid_period = 1.0 / guid_rate_hz;
    st->last_ctrl_t = -1e9;
    st->last_guid_t = -1e9;
    st->u_t_cmd[0] = 1.0;
    st->u_t_cmd[1] = 0.0;
    st->u_t_cmd[2] = 0.0;
    st->delta_cmd[0] = 0.0;
    st->delta_cmd[1] = 0.0;
    st->has_last_t = 0;
    st->last_t = 0.0;
    return 0;
}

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
)
{
    return gnc_init_ex(
        st, x0_imu, nav_filter, imu_spec, gps_spec, guidance_cfg, control_gains,
        NULL, NULL, dt_imu_s, ctrl_rate_hz, guid_rate_hz, p0_override
    );
}

static int update_phase_and_mass(
    GNCEngineState *st,
    double t_s,
    double dt_s,
    const GNCIMUReading *imu,
    int guid_due,
    double r_cm_out[3],
    double v_cm_out[3],
    double q_hat_out[4],
    double omega_hat_out[3]
)
{
    const GNCVehicleConfig *v = &st->vehicle;
    double f_x_corr = imu->f_meas_b[0] - st->nav.x[13];
    if (st->phase == GNC_PHASE_S1_BURN) {
        double m = v->is_liquid
            ? (st->m_hat - st->throttle_cmd * v->s1_mdot_kg_s * dt_s)
            : (v->s1_m_full - v->s1_mdot_kg_s * t_s);
        st->m_hat = (m > v->s1_m_empty) ? m : v->s1_m_empty;
        double bo_thresh = v->is_liquid ? (0.3 * GNC_G0_STD) : GNC_G0_STD;
        int bo_armed = v->is_liquid ? (t_s > 0.5 * v->s1_burn_s || st->m_hat <= v->s1_m_empty + 5.0) : (t_s > 5.0);
        if (bo_armed && f_x_corr < bo_thresh) {
            st->burnout_timer += dt_s;
            if (st->burnout_timer >= 0.05) {
                st->has_t_bo1 = 1;
                st->t_bo1 = t_s;
                st->burnout_timer = 0.0;
                st->throttle_cmd = 0.0;
                st->phase = GNC_PHASE_COAST;
                gnc_attitude_reset_filters(&st->control);
            }
        } else {
            st->burnout_timer = 0.0;
        }
        return 0;
    }
    if (st->phase == GNC_PHASE_COAST) {
        st->throttle_cmd = 0.0;
        if (!guid_due) {
            return 0;
        }
        gnc_nav_cm_state(
            &st->nav, st->m_hat, 0, imu->omega_meas_b,
            r_cm_out, v_cm_out, q_hat_out, omega_hat_out
        );
        if (gnc_guidance_should_stage(&st->guidance, t_s, st->t_bo1, r_cm_out, v_cm_out)) {
            st->has_t_stage = 1;
            st->t_stage = t_s;
            st->m_hat = v->s2_m_full;
            st->burnout_timer = 0.0;
            st->throttle_cmd = 1.0;
            st->phase = GNC_PHASE_S2_BURN;
            st->last_guid_t = -1e9;
            st->last_ctrl_t = -1e9;
            gnc_attitude_reset_filters(&st->control);
            return 0;
        }
        return 1;
    }
    if (st->phase == GNC_PHASE_S2_BURN) {
        double t_elapsed = t_s - st->t_stage;
        double m = v->is_liquid
            ? (st->m_hat - st->throttle_cmd * v->s2_mdot_kg_s * dt_s)
            : (v->s2_m_full - v->s2_mdot_kg_s * t_elapsed);
        st->m_hat = (m > v->s2_m_empty) ? m : v->s2_m_empty;

        /* Liquid Stage 2: commanded SECO on reaching target circular speed */
        if (v->is_liquid && t_elapsed > 10.0) {
            gnc_nav_cm_state(
                &st->nav, st->m_hat, 1, imu->omega_meas_b,
                r_cm_out, v_cm_out, q_hat_out, omega_hat_out
            );
            double rm = sqrt(r_cm_out[0] * r_cm_out[0] + r_cm_out[1] * r_cm_out[1] + r_cm_out[2] * r_cm_out[2]);
            double inv_r = 1.0 / rm;
            double urx = r_cm_out[0] * inv_r;
            double ury = r_cm_out[1] * inv_r;
            double urz = r_cm_out[2] * inv_r;
            double v_r = v_cm_out[0] * urx + v_cm_out[1] * ury + v_cm_out[2] * urz;
            double v_sq = v_cm_out[0] * v_cm_out[0] + v_cm_out[1] * v_cm_out[1] + v_cm_out[2] * v_cm_out[2];
            double v_h_sq = v_sq - v_r * v_r;
            double v_h = sqrt((v_h_sq > 0.0) ? v_h_sq : 0.0);
            if (v_h >= st->guidance.v_circ_target - 0.1) {
                st->has_t_bo2 = 1;
                st->t_bo2 = t_s;
                st->burnout_timer = 0.0;
                st->throttle_cmd = 0.0;
                st->guidance.seco_cmd = 1;
                st->phase = GNC_PHASE_ORBIT;
                return 1;
            }
            if (t_elapsed > 5.0 && f_x_corr < GNC_G0_STD) {
                st->burnout_timer += dt_s;
                if (st->burnout_timer >= 0.05) {
                    st->has_t_bo2 = 1;
                    st->t_bo2 = t_s;
                    st->burnout_timer = 0.0;
                    st->throttle_cmd = 0.0;
                    st->phase = GNC_PHASE_ORBIT;
                }
            } else {
                st->burnout_timer = 0.0;
            }
            return 1;
        }

        if (t_elapsed > 5.0 && f_x_corr < GNC_G0_STD) {
            st->burnout_timer += dt_s;
            if (st->burnout_timer >= 0.05) {
                st->has_t_bo2 = 1;
                st->t_bo2 = t_s;
                st->burnout_timer = 0.0;
                st->throttle_cmd = 0.0;
                st->phase = GNC_PHASE_ORBIT;
            }
        } else {
            st->burnout_timer = 0.0;
        }
        return 0;
    }
    st->throttle_cmd = 0.0;
    return 0;
}

int gnc_step(
    GNCEngineState *st,
    double t_s,
    const GNCIMUReading *imu,
    const GNCGPSReading *gps,
    GNCTVCCommand *cmd
)
{
    double dt_s = 0.0;
    if (st->has_last_t) {
        double d = t_s - st->last_t;
        dt_s = (d > 0.0) ? d : 0.0;
    }
    st->has_last_t = 1;
    st->last_t = t_s;

    /* Navigation (N) */
    if (dt_s > 0.0) {
        int rc = gnc_nav_predict(&st->nav, t_s - dt_s, dt_s, imu);
        if (rc != 0) {
            return rc;
        }
    }
    if (gps != NULL && gps->valid) {
        int rc = gnc_nav_update_gps(&st->nav, t_s, gps);
        if (rc != 0) {
            return rc;
        }
    }

    /* Phase / burnout / staging / liquid SECO logic */
    int guid_due = ((t_s - st->last_guid_t) >= st->guid_period - 1e-9) ? 1 : 0;
    double r_cm[3], v_cm[3], q_hat[4], omega_hat[3];
    int have_cm = update_phase_and_mass(
        st, t_s, dt_s, imu, guid_due, r_cm, v_cm, q_hat, omega_hat
    );
    int staged = gnc_is_staged(st);
    guid_due = ((t_s - st->last_guid_t) >= st->guid_period - 1e-9) ? 1 : 0;
    int ctrl_due = ((t_s - st->last_ctrl_t) >= st->ctrl_period - 1e-9) ? 1 : 0;

    if (guid_due || ctrl_due) {
        if (!have_cm) {
            gnc_nav_cm_state(
                &st->nav, st->m_hat, staged, imu->omega_meas_b,
                r_cm, v_cm, q_hat, omega_hat
            );
        }

        /* Guidance (G) at 10 Hz */
        if (guid_due) {
            st->last_guid_t = t_s;
            gnc_guidance_compute(
                &st->guidance, t_s, st->phase, r_cm, v_cm, st->m_hat,
                st->has_t_stage, st->t_stage, st->u_t_cmd
            );
            st->throttle_cmd = gnc_guidance_compute_throttle(
                &st->guidance, t_s, st->phase, st->m_hat
            );
        }

        /* Attitude Control (C) at 100 Hz */
        if (ctrl_due) {
            st->last_ctrl_t = t_s;
            double thrust_n = 0.0;
            if (st->phase == GNC_PHASE_S1_BURN) {
                thrust_n = st->throttle_cmd * st->vehicle.s1_thrust_n;
            } else if (st->phase == GNC_PHASE_S2_BURN) {
                thrust_n = st->throttle_cmd * st->vehicle.s2_thrust_n;
            }
            gnc_attitude_compute(
                &st->control, q_hat, omega_hat, st->u_t_cmd,
                st->m_hat, staged, thrust_n, st->guidance.rate_null_mode,
                st->delta_cmd
            );
        }
    }

    if (cmd != NULL) {
        cmd->stage1_cmd = (st->phase == GNC_PHASE_S1_BURN) ? 1.0 : 0.0;
        cmd->stage2_cmd = (st->phase == GNC_PHASE_S2_BURN) ? 1.0 : 0.0;
        cmd->staged_cmd = staged ? 1.0 : 0.0;
        cmd->delta_cmd_rad[0] = st->delta_cmd[0];
        cmd->delta_cmd_rad[1] = st->delta_cmd[1];
        cmd->phase = (int)st->phase;
        cmd->u_thrust_eci[0] = st->u_t_cmd[0];
        cmd->u_thrust_eci[1] = st->u_t_cmd[1];
        cmd->u_thrust_eci[2] = st->u_t_cmd[2];
        cmd->psi_gems_rad = st->guidance.psi_gems_rad;
        cmd->throttle_cmd = st->throttle_cmd;
    }
    return 0;
}
