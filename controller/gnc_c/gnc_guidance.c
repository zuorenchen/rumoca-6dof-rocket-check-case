#include "gnc_guidance.h"

#include <math.h>
#include <string.h>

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
    double mass_kg,
    double t_go,
    double *L,
    double *J,
    double *S,
    double *Q
)
{
    double v_e = GNC_S2_ISP_S * GNC_G0_STD;
    double tau_nom = mass_kg / GNC_S2_MDOT_KG_S;
    double tau_min = t_go + 1e-3;
    double tau = (tau_nom > tau_min) ? tau_nom : tau_min;
    *L = v_e * log(tau / (tau - t_go));
    *J = (*L) * tau - v_e * t_go;
    *S = -(*L) * (tau - t_go) + v_e * t_go;
    *Q = (*S) * tau - 0.5 * v_e * t_go * t_go;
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
        return gnc_clamp(fpa_rel - kick_offset, 30.0 * GNC_DEG2RAD, 0.5 * GNC_PI);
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
    return gnc_clamp(fpa_rel + trim_rad, 30.0 * GNC_DEG2RAD, 0.5 * GNC_PI);
}

void gnc_guidance_init(GNCGuidanceState *g, const GNCGuidanceConfig *cfg)
{
    memset(g, 0, sizeof(*g));
    g->cfg = *cfg;
    g->r_target = GNC_RE_WGS84 + cfg->target_alt_m;
    g->v_circ_target = sqrt(GNC_MU_WGS84 / g->r_target);
    double L0 = 0.0, J0 = 0.0, S0 = 0.0, Q0 = 0.0;
    s2_burn_integrals(GNC_S2_M_FULL, GNC_S2_BURN_S, &L0, &J0, &S0, &Q0);
    g->nominal_dt_pre_s = J0 / L0;
    g->last_u_r = 0.0;
    g->last_psi = 0.0;
    g->gems_sign = 1.0;
    g->has_s2_hold_u_eci = 0;
    g->rate_null_mode = 0;
    g->psi_gems_rad = 0.0;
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
        if (t_s >= GNC_S1_BURN_S - g->cfg.s1_hold_before_bo_s) {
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

    /* Phase == GNC_PHASE_S2_BURN: Closed-loop PEG + GEMS excess-dV yaw weave */
    (void)has_t_stage;
    double t_elapsed = t_s - t_stage;
    double t_go = GNC_S2_BURN_S - t_elapsed;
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

    double rm = sqrt(r_cm[0] * r_cm[0] + r_cm[1] * r_cm[1] + r_cm[2] * r_cm[2]);
    double v_r = v_cm[0] * u_r[0] + v_cm[1] * u_r[1] + v_cm[2] * u_r[2];
    double v_e = v_cm[0] * u_e[0] + v_cm[1] * u_e[1] + v_cm[2] * u_e[2];
    double v_n = v_cm[0] * u_n[0] + v_cm[1] * u_n[1] + v_cm[2] * u_n[2];
    double v_h = hypot(v_e, v_n);

    double a_eff_now = -GNC_MU_WGS84 / (rm * rm) + (v_h * v_h) / rm;
    double a_eff_tgt = -GNC_MU_WGS84 / (g->r_target * g->r_target)
                     + (g->v_circ_target * g->v_circ_target) / g->r_target;
    double g_bar = 0.5 * (a_eff_now + a_eff_tgt);

    double L = 0.0, J = 0.0, S = 0.0, Q = 0.0;
    s2_burn_integrals(mass_kg, t_go, &L, &J, &S, &Q);
    double dv_r = -v_r - g_bar * t_go;
    double dr = g->r_target - rm - v_r * t_go - 0.5 * g_bar * t_go * t_go;

    double det = L * Q - J * S;
    double u_r_cmd = g->last_u_r;
    if (fabs(det) > 1e-6) {
        double A = (dv_r * Q - dr * J) / det;
        u_r_cmd = gnc_clamp(A, -0.85, 0.85);
    }
    g->last_u_r = u_r_cmd;

    /* GEMS: bleed excess solid-motor dV via symmetric out-of-plane yaw weave */
    double hs_sq = 1.0 - u_r_cmd * u_r_cmd;
    double horiz_scale = sqrt((hs_sq > 0.05) ? hs_sq : 0.05);
    double dv_rem_horiz = L * horiz_scale;
    double dv_req_raw = g->v_circ_target - v_e;
    double dv_req = (dv_req_raw > 0.0) ? dv_req_raw : 0.0;
    double psi_mag = 0.0;
    if (dv_rem_horiz > dv_req + 1.0) {
        double cos_min = cos(g->cfg.max_gems_yaw_deg * GNC_DEG2RAD);
        double cos_psi = gnc_clamp(dv_req / dv_rem_horiz, cos_min, 1.0);
        psi_mag = acos(cos_psi);
    }

    if (psi_mag > 1e-4) {
        if (t_go < 0.65 * GNC_S2_BURN_S && g->gems_sign * v_n > 5.0) {
            g->gems_sign = -g->gems_sign;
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
