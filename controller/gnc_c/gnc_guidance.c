#include "gnc_guidance.h"

#include <math.h>
#include <string.h>

#include "gnc_executive.h"

static void local_enu_basis(const double r_eci[3], double u_r[3], double u_e[3], double u_n[3])
{
    double rx = r_eci[0], ry = r_eci[1], rz = r_eci[2];
    double inv_r = 1.0 / sqrt(rx * rx + ry * ry + rz * rz);
    u_r[0] = rx * inv_r;
    u_r[1] = ry * inv_r;
    u_r[2] = rz * inv_r;

    /* east = z_hat x u_r = (-u_r[1], u_r[0], 0) */
    double em = hypot(u_r[1], u_r[0]);
    if (em < 1e-8) {
        u_e[0] = 0.0;
        u_e[1] = 1.0;
        u_e[2] = 0.0;
    } else {
        double inv_e = 1.0 / em;
        u_e[0] = -u_r[1] * inv_e;
        u_e[1] = u_r[0] * inv_e;
        u_e[2] = 0.0;
    }

    /* u_n = u_r x u_e */
    u_n[0] = u_r[1] * u_e[2] - u_r[2] * u_e[1];
    u_n[1] = u_r[2] * u_e[0] - u_r[0] * u_e[2];
    u_n[2] = u_r[0] * u_e[1] - u_r[1] * u_e[0];
}

static void s2_burn_integrals(
    const GNCVehicleConfig *v,
    double mass_kg,
    double t_go,
    double *L,
    double *J,
    double *S,
    double *Q
)
{
    double v_e = v->s2_isp_s * GNC_G0_STD;
    double tau_nom = mass_kg / v->s2_mdot_kg_s;
    double tau_min = t_go + 1e-3;
    double tau = (tau_nom > tau_min) ? tau_nom : tau_min;
    *L = v_e * log(tau / (tau - t_go));
    *J = (*L) * tau - v_e * t_go;
    *S = -(*L) * (tau - t_go) + v_e * t_go;
    *Q = (*S) * tau - 0.5 * v_e * t_go * t_go;
}

static double estimate_liquid_tgo(
    const GNCVehicleConfig *v,
    double mass_kg,
    double dv_req
)
{
    if (dv_req <= 0.0) {
        return 0.5;
    }
    double v_e = v->s2_isp_s * GNC_G0_STD;
    double mdot = v->s2_mdot_kg_s;
    double a_cap = v->max_axial_g * GNC_G0_STD;
    double m_cap = (a_cap > 0.0) ? (v->s2_thrust_n / a_cap) : 0.0;
    double m_end = mass_kg * exp(-dv_req / v_e);
    double t_go = 0.0;
    if (m_cap <= 0.0 || m_end >= m_cap) {
        t_go = (mass_kg - m_end) / mdot;
    } else if (mass_kg <= m_cap) {
        t_go = dv_req / a_cap;
    } else {
        double t1 = (mass_kg - m_cap) / mdot;
        double dv1 = v_e * log(mass_kg / m_cap);
        double t2 = (dv_req - dv1) / a_cap;
        t_go = t1 + t2;
    }
    double tau_rem = (mass_kg - v->s2_m_empty) / mdot;
    if (tau_rem < 0.5) {
        tau_rem = 0.5;
    }
    double t_hi = (v->is_liquid && m_cap > 0.0) ? (1.8 * tau_rem + 20.0) : tau_rem;
    return gnc_clamp(t_go, 0.5, t_hi);
}

static double s1_pitch_rad(
    const GNCGuidanceState *g,
    double t_s,
    const double r_cm[3],
    const double v_cm[3],
    const double u_r[3],
    const double u_e[3]
)
{
    const GNCGuidanceConfig *cfg = &g->cfg;
    if (t_s <= cfg->vertical_rise_s) {
        return 0.5 * GNC_PI;
    }
    double min_pitch_rad = (g->vehicle.is_liquid ? 12.0 : 30.0) * GNC_DEG2RAD;

    /* Earth-relative velocity pitch angle (zero-AoA gravity turn reference) */
    double vrx = v_cm[0] + GNC_OMEGA_E * r_cm[1];
    double vry = v_cm[1] - GNC_OMEGA_E * r_cm[0];
    double vrz = v_cm[2];
    double v_vert = vrx * u_r[0] + vry * u_r[1] + vrz * u_r[2];
    double v_east_raw = vrx * u_e[0] + vry * u_e[1] + vrz * u_e[2];
    double v_east = (v_east_raw > 1.0) ? v_east_raw : 1.0;
    double fpa_rel = atan2(v_vert, v_east);

    /* C1-continuous raised-cosine pitchover pulse below fpa_rel */
    if (t_s < cfg->kick_end_s) {
        double denom = cfg->kick_end_s - cfg->vertical_rise_s;
        if (denom < 1e-6) {
            denom = 1e-6;
        }
        double s = (t_s - cfg->vertical_rise_s) / denom;
        double pulse = 0.5 * (1.0 - cos(2.0 * GNC_PI * s));
        double kick_offset = (cfg->kick_bias_deg * GNC_DEG2RAD) * pulse;
        return gnc_clamp(fpa_rel - kick_offset, min_pitch_rad, 0.5 * GNC_PI);
    }

    /* Gentle bounded trim on predicted coast apogee error */
    double h_apo_pred = 0.0, t_apo_unused = 0.0;
    gnc_predict_kepler_apogee(r_cm, v_cm, &h_apo_pred, &t_apo_unused);
    double alt_m = sqrt(r_cm[0] * r_cm[0] + r_cm[1] * r_cm[1] + r_cm[2] * r_cm[2]) - GNC_RE_WGS84;
    double trim_weight = gnc_clamp((alt_m - 12000.0) / 15000.0, 0.0, 1.0);
    double trim_rad = 0.0;
    if (isfinite(h_apo_pred) && alt_m > 12000.0 && cfg->s1_apogee_trim_gain_deg_per_km > 0.0) {
        double err_km = (h_apo_pred - cfg->target_alt_m) / 1e3;
        double trim_deg = gnc_clamp(
            -cfg->s1_apogee_trim_gain_deg_per_km * err_km,
            -cfg->s1_apogee_trim_max_deg,
            cfg->s1_apogee_trim_max_deg
        );
        trim_rad = (trim_deg * GNC_DEG2RAD) * trim_weight;
    }
    return gnc_clamp(fpa_rel + trim_rad, min_pitch_rad, 0.5 * GNC_PI);
}

void gnc_guidance_init_ex(
    GNCGuidanceState *g,
    const GNCGuidanceConfig *cfg,
    const GNCVehicleConfig *vehicle
)
{
    memset(g, 0, sizeof(*g));
    g->cfg = *cfg;
    if (vehicle != NULL) {
        g->vehicle = *vehicle;
    } else {
        gnc_default_vehicle_nesc(&g->vehicle);
    }
    g->r_target = GNC_RE_WGS84 + cfg->target_alt_m;
    if (g->vehicle.is_liquid) {
        double re_r = GNC_RE_WGS84 / g->r_target;
        g->v_circ_target = sqrt((GNC_MU_WGS84 / g->r_target) * (1.0 + 1.5 * GNC_J2_WGS84 * re_r * re_r));
    } else {
        g->v_circ_target = sqrt(GNC_MU_WGS84 / g->r_target);
    }
    double L0 = 0.0, J0 = 0.0, S0 = 0.0, Q0 = 0.0;
    s2_burn_integrals(&g->vehicle, g->vehicle.s2_m_full, g->vehicle.s2_burn_s, &L0, &J0, &S0, &Q0);
    g->nominal_dt_pre_s = J0 / L0;
    g->last_u_r = 0.0;
    g->last_psi = 0.0;
    g->gems_sign = 1.0;
    g->has_s2_hold_u_eci = 0;
    g->rate_null_mode = 0;
    g->psi_gems_rad = 0.0;
    g->t_go_est = g->vehicle.s2_burn_s;
    g->seco_cmd = 0;
}

void gnc_guidance_init(GNCGuidanceState *g, const GNCGuidanceConfig *cfg)
{
    gnc_guidance_init_ex(g, cfg, NULL);
}

void gnc_predict_kepler_apogee(
    const double r_eci[3],
    const double v_eci[3],
    double *h_apo_m,
    double *time_to_apo_s
)
{
    double rx = r_eci[0], ry = r_eci[1], rz = r_eci[2];
    double vx = v_eci[0], vy = v_eci[1], vz = v_eci[2];
    double rm = sqrt(rx * rx + ry * ry + rz * rz);
    double vm2 = vx * vx + vy * vy + vz * vz;
    double eps = 0.5 * vm2 - GNC_MU_WGS84 / rm;
    if (eps >= -1e-6) {
        *h_apo_m = INFINITY;
        *time_to_apo_s = INFINITY;
        return;
    }
    double a = -GNC_MU_WGS84 / (2.0 * eps);
    /* h = r x v */
    double hx = ry * vz - rz * vy;
    double hy = rz * vx - rx * vz;
    double hz = rx * vy - ry * vx;
    double inv_mu = 1.0 / GNC_MU_WGS84;
    double inv_r = 1.0 / rm;
    /* e = (v x h) / mu - r / |r| */
    double ex = (vy * hz - vz * hy) * inv_mu - rx * inv_r;
    double ey = (vz * hx - vx * hz) * inv_mu - ry * inv_r;
    double ez = (vx * hy - vy * hx) * inv_mu - rz * inv_r;
    double ecc = sqrt(ex * ex + ey * ey + ez * ez);
    double ra = a * (1.0 + ecc);
    *h_apo_m = ra - GNC_RE_WGS84;
    if (ecc < 1e-8) {
        *time_to_apo_s = 0.0;
        return;
    }
    double rv = rx * vx + ry * vy + rz * vz;
    double cos_e = gnc_clamp((1.0 - rm / a) / ecc, -1.0, 1.0);
    double sin_e = gnc_clamp(rv / (ecc * sqrt(GNC_MU_WGS84 * a)), -1.0, 1.0);
    double e_anom = atan2(sin_e, cos_e);
    double mean_anom = e_anom - ecc * sin(e_anom);
    if (mean_anom < 0.0) {
        mean_anom += 2.0 * GNC_PI;
    }
    double n_mean = sqrt(GNC_MU_WGS84 / (a * a * a));
    *time_to_apo_s = (mean_anom <= GNC_PI) ? ((GNC_PI - mean_anom) / n_mean) : 0.0;
}

int gnc_guidance_should_stage(
    const GNCGuidanceState *g,
    double t_s,
    double t_bo1,
    const double r_cm[3],
    const double v_cm[3]
)
{
    double coast_elapsed = t_s - t_bo1;
    if (g->vehicle.is_liquid) {
        return (coast_elapsed >= g->vehicle.coast_s) ? 1 : 0;
    }
    if (coast_elapsed < 10.0) {
        return 0;
    }
    if (g->cfg.has_coast_trigger_override) {
        return (coast_elapsed >= g->cfg.coast_trigger_override_s) ? 1 : 0;
    }
    double h_apo = 0.0, t_to_apo = 0.0;
    gnc_predict_kepler_apogee(r_cm, v_cm, &h_apo, &t_to_apo);
    double dt_pre = g->nominal_dt_pre_s;
    if (isfinite(h_apo) && h_apo < g->cfg.target_alt_m - 5000.0) {
        double bumped = g->nominal_dt_pre_s + 2.5;
        dt_pre = (bumped < 45.0) ? bumped : 45.0;
    }
    if (t_to_apo <= dt_pre) {
        return 1;
    }
    double rv = r_cm[0] * v_cm[0] + r_cm[1] * v_cm[1] + r_cm[2] * v_cm[2];
    return (rv <= 0.0) ? 1 : 0;
}

double gnc_guidance_compute_throttle(
    const GNCGuidanceState *g,
    double t_s,
    GNCPhase phase,
    double mass_kg
)
{
    const GNCVehicleConfig *v = &g->vehicle;
    if (!v->is_liquid) {
        return 1.0;
    }
    if (phase == GNC_PHASE_COAST || phase == GNC_PHASE_ORBIT) {
        return 0.0;
    }
    double thr = 1.0;
    double thrust_vac = (phase == GNC_PHASE_S1_BURN) ? v->s1_thrust_n : v->s2_thrust_n;
    if (phase == GNC_PHASE_S1_BURN && v->max_q_throttle > 0.0 && v->max_q_throttle < 1.0) {
        const double ramp_s = 2.0;
        double t0 = v->max_q_start_s;
        double t1 = v->max_q_end_s;
        if (t_s >= t0 - ramp_s && t_s <= t1 + ramp_s) {
            double w = 1.0;
            if (t_s < t0) {
                w = (t_s - (t0 - ramp_s)) / ramp_s;
            } else if (t_s > t1) {
                w = ((t1 + ramp_s) - t_s) / ramp_s;
            }
            w = gnc_clamp(w, 0.0, 1.0);
            double thr_q = 1.0 - w * (1.0 - v->max_q_throttle);
            if (thr_q < thr) {
                thr = thr_q;
            }
        }
    }
    if (v->max_axial_g > 0.0 && thrust_vac > 0.0 && mass_kg > 0.0) {
        double a_max = v->max_axial_g * GNC_G0_STD;
        double thr_g = (a_max * mass_kg) / thrust_vac;
        if (thr_g < thr) {
            thr = thr_g;
        }
    }
    return gnc_clamp(thr, v->min_throttle, 1.0);
}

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
)
{
    double u_r[3], u_e[3], u_n[3];
    local_enu_basis(r_cm, u_r, u_e, u_n);
    g->rate_null_mode = 0;
    g->psi_gems_rad = 0.0;

    if (phase == GNC_PHASE_S1_BURN) {
        if (!g->vehicle.is_liquid && t_s >= g->vehicle.s1_burn_s - g->cfg.s1_hold_before_bo_s) {
            g->rate_null_mode = 1;
        }
        double pitch = s1_pitch_rad(g, t_s, r_cm, v_cm, u_r, u_e);
        double sp = sin(pitch);
        double cp = cos(pitch);
        double ux = sp * u_r[0] + cp * u_e[0];
        double uy = sp * u_r[1] + cp * u_e[1];
        double uz = sp * u_r[2] + cp * u_e[2];
        double inv_n = 1.0 / sqrt(ux * ux + uy * uy + uz * uz);
        u_thrust_eci[0] = ux * inv_n;
        u_thrust_eci[1] = uy * inv_n;
        u_thrust_eci[2] = uz * inv_n;
        return;
    }

    if (phase == GNC_PHASE_COAST || phase == GNC_PHASE_ORBIT) {
        g->has_s2_hold_u_eci = 0;
        u_thrust_eci[0] = u_e[0];
        u_thrust_eci[1] = u_e[1];
        u_thrust_eci[2] = u_e[2];
        return;
    }

    /* Phase == GNC_PHASE_S2_BURN: Closed-loop PEG (+ GEMS yaw weave for solid S2) */
    (void)has_t_stage;
    double rm = sqrt(r_cm[0] * r_cm[0] + r_cm[1] * r_cm[1] + r_cm[2] * r_cm[2]);
    double v_r = v_cm[0] * u_r[0] + v_cm[1] * u_r[1] + v_cm[2] * u_r[2];
    double v_e = v_cm[0] * u_e[0] + v_cm[1] * u_e[1] + v_cm[2] * u_e[2];
    double v_n = v_cm[0] * u_n[0] + v_cm[1] * u_n[1] + v_cm[2] * u_n[2];
    double v_h = hypot(v_e, v_n);

    double t_elapsed = t_s - t_stage;
    double t_go = g->vehicle.s2_burn_s - t_elapsed;
    if (g->vehicle.is_liquid) {
        double dv_req = g->v_circ_target - v_h;
        t_go = estimate_liquid_tgo(&g->vehicle, mass_kg, dv_req);
        g->t_go_est = t_go;
    } else {
        g->t_go_est = t_go;
    }

    if (t_go <= g->cfg.peg_freeze_tgo_s) {
        if (g->has_s2_hold_u_eci) {
            g->psi_gems_rad = g->gems_sign * g->last_psi;
            u_thrust_eci[0] = g->s2_hold_u_eci[0];
            u_thrust_eci[1] = g->s2_hold_u_eci[1];
            u_thrust_eci[2] = g->s2_hold_u_eci[2];
            return;
        }
        if (t_go < 0.5) {
            t_go = 0.5;
        }
    }

    double a_eff_now = -GNC_MU_WGS84 / (rm * rm) + (v_h * v_h) / rm;
    double a_eff_tgt = -GNC_MU_WGS84 / (g->r_target * g->r_target)
                     + (g->v_circ_target * g->v_circ_target) / g->r_target;
    double g_bar = 0.5 * (a_eff_now + a_eff_tgt);

    double L = 0.0, J = 0.0, S = 0.0, Q = 0.0;
    double u_r_cmd = g->last_u_r;
    if (g->vehicle.is_liquid) {
        /* 4 fixed-point iterations using effective throttle-aware burn integrals */
        double thr_now = gnc_guidance_compute_throttle(g, t_s, phase, mass_kg);
        GNCVehicleConfig v_eff = g->vehicle;
        v_eff.s2_mdot_kg_s = g->vehicle.s2_mdot_kg_s * gnc_clamp(thr_now, g->vehicle.min_throttle, 1.0);
        double dv_h_req = (g->v_circ_target - v_h > 0.0) ? (g->v_circ_target - v_h) : 0.0;
        for (int iter = 0; iter < 4; ++iter) {
            double t_go_i = gnc_clamp(t_go, 0.5, (mass_kg - v_eff.s2_m_empty) / v_eff.s2_mdot_kg_s + 5.0);
            s2_burn_integrals(&v_eff, mass_kg, t_go_i, &L, &J, &S, &Q);
            double dv_r = -v_r - g_bar * t_go_i;
            double dr = g->r_target - rm - v_r * t_go_i - 0.5 * g_bar * t_go_i * t_go_i;
            double det = L * Q - J * S;
            if (fabs(det) > 1e-6) {
                double A = (dv_r * Q - dr * J) / det;
                u_r_cmd = gnc_clamp(A, -0.75, 0.75);
            }
            double hs = sqrt((1.0 - u_r_cmd * u_r_cmd > 0.25) ? (1.0 - u_r_cmd * u_r_cmd) : 0.25);
            t_go = estimate_liquid_tgo(&g->vehicle, mass_kg, dv_h_req / hs);
        }
        g->t_go_est = t_go;
        g->last_u_r = u_r_cmd;
    } else {
        s2_burn_integrals(&g->vehicle, mass_kg, t_go, &L, &J, &S, &Q);
        double dv_r = -v_r - g_bar * t_go;
        double dr = g->r_target - rm - v_r * t_go - 0.5 * g_bar * t_go * t_go;

        double det = L * Q - J * S;
        if (fabs(det) > 1e-6) {
            double A = (dv_r * Q - dr * J) / det;
            u_r_cmd = gnc_clamp(A, -0.85, 0.85);
        }
        g->last_u_r = u_r_cmd;
    }

    double hs_sq = 1.0 - u_r_cmd * u_r_cmd;
    double horiz_scale = sqrt((hs_sq > 0.05) ? hs_sq : 0.05);
    double psi_mag = 0.0;
    if (!g->vehicle.is_liquid) {
        /* GEMS: bleed excess solid-motor dV via symmetric out-of-plane yaw weave */
        double dv_rem_horiz = L * horiz_scale;
        double dv_req_raw = g->v_circ_target - v_e;
        double dv_req = (dv_req_raw > 0.0) ? dv_req_raw : 0.0;
        if (dv_rem_horiz > dv_req + 1.0) {
            double cos_min = cos(g->cfg.max_gems_yaw_deg * GNC_DEG2RAD);
            double cos_psi = gnc_clamp(dv_req / dv_rem_horiz, cos_min, 1.0);
            psi_mag = acos(cos_psi);
        }

        if (psi_mag > 1e-4) {
            if (t_go < 0.65 * g->vehicle.s2_burn_s && g->gems_sign * v_n > 5.0) {
                g->gems_sign = -g->gems_sign;
            }
        } else {
            g->gems_sign = 1.0;
        }
    } else {
        g->gems_sign = 1.0;
    }
    g->last_psi = psi_mag;
    double psi_cmd = g->gems_sign * psi_mag;
    g->psi_gems_rad = psi_cmd;

    double cpsi = cos(psi_cmd);
    double spsi = sin(psi_cmd);
    double uhx = cpsi * u_e[0] + spsi * u_n[0];
    double uhy = cpsi * u_e[1] + spsi * u_n[1];
    double uhz = cpsi * u_e[2] + spsi * u_n[2];
    double ux = u_r_cmd * u_r[0] + horiz_scale * uhx;
    double uy = u_r_cmd * u_r[1] + horiz_scale * uhy;
    double uz = u_r_cmd * u_r[2] + horiz_scale * uhz;
    double inv_n = 1.0 / sqrt(ux * ux + uy * uy + uz * uz);
    u_thrust_eci[0] = ux * inv_n;
    u_thrust_eci[1] = uy * inv_n;
    u_thrust_eci[2] = uz * inv_n;

    if (t_go <= g->cfg.peg_freeze_tgo_s + 0.15) {
        g->s2_hold_u_eci[0] = u_thrust_eci[0];
        g->s2_hold_u_eci[1] = u_thrust_eci[1];
        g->s2_hold_u_eci[2] = u_thrust_eci[2];
        g->has_s2_hold_u_eci = 1;
    }
}
