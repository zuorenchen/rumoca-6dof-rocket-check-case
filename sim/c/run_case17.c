/* Standalone pure-C99 NESC Check-case 17 runner and realtime HIL benchmark.
 * Links Rumoca-generated RocketPlant6DOF_ode.c directly with staging_controller.c.
 */
#define _POSIX_C_SOURCE 199309L

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "RocketModel_Plant_RocketPlant6DOF_ode.h"
#include "staging_controller.h"

#define N_STATE RUMOCA_ROCKETMODEL_PLANT_ROCKETPLANT6DOF_DERIVATIVE_LEN
#define Y_LEN   RUMOCA_ROCKETMODEL_PLANT_ROCKETPLANT6DOF_Y_LEN
#define P_LEN   RUMOCA_ROCKETMODEL_PLANT_ROCKETPLANT6DOF_P_LEN

static const double PI = 3.14159265358979323846;
static const double DEG2RAD = 3.14159265358979323846 / 180.0;
static const double RE_WGS84 = 6378137.0;
static const double OMEGA_E = 7.292115e-5;
static const double FT2M = 0.3048;
static const double LBF2N = 4.4482216152605;
static const double SLUG2KG = 4.4482216152605 / 0.3048;

typedef struct {
    int p_r_start, p_v_start, p_q_start, p_w_start, p_m_start;
    int p_k_jet, p_qnorm, p_smooth;
    int p_s1, p_s2, p_staged;
    int p_Fx, p_Fy, p_Fz, p_Mx, p_My, p_Mz;
    int y_r_ecef, y_v_ned, y_lat, y_lon, y_alt, y_g, y_euler;
    int y_T, y_P, y_rho, y_a, y_mach, y_qbar, y_Faero, y_Maero;
} Slots;

static Slots lookup_slots(void)
{
    Slots s;
    s.p_r_start = RocketModel_Plant_RocketPlant6DOF_p_slot("r_start");
    s.p_v_start = RocketModel_Plant_RocketPlant6DOF_p_slot("v_start");
    s.p_q_start = RocketModel_Plant_RocketPlant6DOF_p_slot("q_start");
    s.p_w_start = RocketModel_Plant_RocketPlant6DOF_p_slot("omega_start");
    s.p_m_start = RocketModel_Plant_RocketPlant6DOF_p_slot("m_start");
    s.p_k_jet   = RocketModel_Plant_RocketPlant6DOF_p_slot("k_jet");
    s.p_qnorm   = RocketModel_Plant_RocketPlant6DOF_p_slot("qnorm_gain");
    s.p_smooth  = RocketModel_Plant_RocketPlant6DOF_p_slot("use_smooth_aero");
    s.p_s1      = RocketModel_Plant_RocketPlant6DOF_p_slot("stage1_cmd");
    s.p_s2      = RocketModel_Plant_RocketPlant6DOF_p_slot("stage2_cmd");
    s.p_staged  = RocketModel_Plant_RocketPlant6DOF_p_slot("staged_cmd");
    s.p_Fx      = RocketModel_Plant_RocketPlant6DOF_p_slot("F_ctrl_bx");
    s.p_Fy      = RocketModel_Plant_RocketPlant6DOF_p_slot("F_ctrl_by");
    s.p_Fz      = RocketModel_Plant_RocketPlant6DOF_p_slot("F_ctrl_bz");
    s.p_Mx      = RocketModel_Plant_RocketPlant6DOF_p_slot("M_ctrl_bx");
    s.p_My      = RocketModel_Plant_RocketPlant6DOF_p_slot("M_ctrl_by");
    s.p_Mz      = RocketModel_Plant_RocketPlant6DOF_p_slot("M_ctrl_bz");

    s.y_r_ecef = RocketModel_Plant_RocketPlant6DOF_y_slot("r_ecef");
    s.y_v_ned  = RocketModel_Plant_RocketPlant6DOF_y_slot("v_ned");
    s.y_lat    = RocketModel_Plant_RocketPlant6DOF_y_slot("lat_deg");
    s.y_lon    = RocketModel_Plant_RocketPlant6DOF_y_slot("lon_deg");
    s.y_alt    = RocketModel_Plant_RocketPlant6DOF_y_slot("alt_m");
    s.y_g      = RocketModel_Plant_RocketPlant6DOF_y_slot("local_grav_m_s2");
    s.y_euler  = RocketModel_Plant_RocketPlant6DOF_y_slot("euler_rpy_deg");
    s.y_T      = RocketModel_Plant_RocketPlant6DOF_y_slot("T_K");
    s.y_P      = RocketModel_Plant_RocketPlant6DOF_y_slot("P_Pa");
    s.y_rho    = RocketModel_Plant_RocketPlant6DOF_y_slot("rho_kg_m3");
    s.y_a      = RocketModel_Plant_RocketPlant6DOF_y_slot("a_sound_m_s");
    s.y_mach   = RocketModel_Plant_RocketPlant6DOF_y_slot("mach");
    s.y_qbar   = RocketModel_Plant_RocketPlant6DOF_y_slot("qbar_Pa");
    s.y_Faero  = RocketModel_Plant_RocketPlant6DOF_y_slot("F_aero_b");
    s.y_Maero  = RocketModel_Plant_RocketPlant6DOF_y_slot("M_aero_cm_b");
    return s;
}

static void apply_cmd(double *p, const Slots *s, const ControlCmd *cmd)
{
    p[s->p_s1] = cmd->stage1_cmd;
    p[s->p_s2] = cmd->stage2_cmd;
    p[s->p_staged] = cmd->staged_cmd;
    p[s->p_Fx] = cmd->F_ctrl_b[0];
    p[s->p_Fy] = cmd->F_ctrl_b[1];
    p[s->p_Fz] = cmd->F_ctrl_b[2];
    p[s->p_Mx] = cmd->M_ctrl_b[0];
    p[s->p_My] = cmd->M_ctrl_b[1];
    p[s->p_Mz] = cmd->M_ctrl_b[2];
}

static void dcm_to_quat(const double C[3][3], double q[4])
{
    double tr = C[0][0] + C[1][1] + C[2][2];
    if (tr > 0.0) {
        double S = sqrt(tr + 1.0) * 2.0;
        q[0] = 0.25 * S;
        q[1] = (C[2][1] - C[1][2]) / S;
        q[2] = (C[0][2] - C[2][0]) / S;
        q[3] = (C[1][0] - C[0][1]) / S;
    } else if (C[0][0] > C[1][1] && C[0][0] > C[2][2]) {
        double S = sqrt(1.0 + C[0][0] - C[1][1] - C[2][2]) * 2.0;
        q[0] = (C[2][1] - C[1][2]) / S;
        q[1] = 0.25 * S;
        q[2] = (C[0][1] + C[1][0]) / S;
        q[3] = (C[0][2] + C[2][0]) / S;
    } else if (C[1][1] > C[2][2]) {
        double S = sqrt(1.0 + C[1][1] - C[0][0] - C[2][2]) * 2.0;
        q[0] = (C[0][2] - C[2][0]) / S;
        q[1] = (C[0][1] + C[1][0]) / S;
        q[2] = 0.25 * S;
        q[3] = (C[1][2] + C[2][1]) / S;
    } else {
        double S = sqrt(1.0 + C[2][2] - C[0][0] - C[1][1]) * 2.0;
        q[0] = (C[1][0] - C[0][1]) / S;
        q[1] = (C[0][2] + C[2][0]) / S;
        q[2] = (C[1][2] + C[2][1]) / S;
        q[3] = 0.25 * S;
    }
    double n = sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
    for (int i = 0; i < 4; ++i) q[i] /= n;
}

static void init_case17_state(double y[Y_LEN], double p[P_LEN], const Slots *s)
{
    memset(y, 0, sizeof(double) * Y_LEN);
    memcpy(p, RocketModel_Plant_RocketPlant6DOF_default_p, sizeof(double) * P_LEN);

    /* Geodetic (0, 0, 0) -> ECI [re, 0, 0] */
    double r0[3] = {RE_WGS84, 0.0, 0.0};
    /* NED velocity [0, 0, -0.32808399 ft/s] = [0, 0, -0.1 m/s] -> ECI [0.1, omega_e*re, 0] */
    double v0[3] = {0.32808399 * FT2M, OMEGA_E * RE_WGS84, 0.0};
    /* C_in at (lat=0, lon=0): N=-z? No: N=(0,0,1), E=(0,1,0), D=(-1,0,0) */
    double C_in[3][3] = {
        { 0.0, 0.0, -1.0},
        { 0.0, 1.0,  0.0},
        { 1.0, 0.0,  0.0}
    };
    double pitch = 55.22 * DEG2RAD;
    double yaw = 90.0 * DEG2RAD;
    double cp = cos(pitch), sp = sin(pitch);
    double cy = cos(yaw), sy = sin(yaw);
    /* C_nb = Rz(yaw) * Ry(pitch) * Rx(0) */
    double C_nb[3][3] = {
        { cy * cp, -sy,  cy * sp},
        { sy * cp,  cy,  sy * sp},
        {-sp,       0.0, cp     }
    };
    double C_ib[3][3] = {{0}};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                C_ib[i][j] += C_in[i][k] * C_nb[k][j];

    double q0[4];
    dcm_to_quat(C_ib, q0);
    /* Zero rate wrt ECEF -> omega_b = C_ib^T * [0, 0, omega_e] */
    double w0[3] = {
        C_ib[2][0] * OMEGA_E,
        C_ib[2][1] * OMEGA_E,
        C_ib[2][2] * OMEGA_E
    };

    for (int i = 0; i < 3; ++i) {
        y[i] = r0[i]; p[s->p_r_start + i] = r0[i];
        y[3 + i] = v0[i]; p[s->p_v_start + i] = v0[i];
        y[10 + i] = w0[i]; p[s->p_w_start + i] = w0[i];
    }
    for (int i = 0; i < 4; ++i) {
        y[6 + i] = q0[i]; p[s->p_q_start + i] = q0[i];
    }
    y[13] = 314000.0;
    p[s->p_m_start] = 314000.0;
    p[s->p_k_jet] = 0.5;
    p[s->p_qnorm] = 1.0;
    p[s->p_smooth] = 0.0;
    RocketModel_Plant_RocketPlant6DOF_init_params(p);
    (void)PI;
}

static void rk4_step(double t, double h, const double y[Y_LEN], const double p[P_LEN], double y_out[Y_LEN])
{
    double yt[Y_LEN];
    double k1[N_STATE], k2[N_STATE], k3[N_STATE], k4[N_STATE];
    memcpy(yt, y, sizeof(double) * Y_LEN);

    RocketModel_Plant_RocketPlant6DOF_derivative_rhs(t, yt, p, k1);
    for (int i = 0; i < N_STATE; ++i) yt[i] = y[i] + 0.5 * h * k1[i];
    RocketModel_Plant_RocketPlant6DOF_derivative_rhs(t + 0.5 * h, yt, p, k2);
    for (int i = 0; i < N_STATE; ++i) yt[i] = y[i] + 0.5 * h * k2[i];
    RocketModel_Plant_RocketPlant6DOF_derivative_rhs(t + 0.5 * h, yt, p, k3);
    for (int i = 0; i < N_STATE; ++i) yt[i] = y[i] + h * k3[i];
    RocketModel_Plant_RocketPlant6DOF_derivative_rhs(t + h, yt, p, k4);

    memcpy(y_out, y, sizeof(double) * Y_LEN);
    for (int i = 0; i < N_STATE; ++i)
        y_out[i] = y[i] + (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
}

/* Bisection over RK4 step to locate event root to machine time precision (< 1e-13 s). */
static double find_root_step(
    const StagingController *ctrl, double t0, double h, const double y0[Y_LEN], const double p[P_LEN],
    double y_root[Y_LEN])
{
    double lo = 0.0, hi = h;
    double yt[Y_LEN];
    double glo = staging_controller_event_fn(ctrl, t0, y0[13]);
    for (int iter = 0; iter < 56; ++iter) {
        double mid = 0.5 * (lo + hi);
        rk4_step(t0, mid, y0, p, yt);
        double gm = staging_controller_event_fn(ctrl, t0 + mid, yt[13]);
        if ((glo > 0.0 && gm > 0.0) || (glo < 0.0 && gm < 0.0)) {
            lo = mid;
            glo = gm;
        } else {
            hi = mid;
        }
        if (hi - lo <= 1e-13) break;
    }
    double h_root = 0.5 * (lo + hi);
    rk4_step(t0, h_root, y0, p, y_root);
    return h_root;
}

static void write_csv_header(FILE *fp)
{
    fprintf(fp,
        "time,eiPosition_ft_X,eiPosition_ft_Y,eiPosition_ft_Z,"
        "gePosition_ft_X,gePosition_ft_Y,gePosition_ft_Z,"
        "eiVelocity_ft_s_X,eiVelocity_ft_s_Y,eiVelocity_ft_s_Z,"
        "feVelocity_ft_s_X,feVelocity_ft_s_Y,feVelocity_ft_s_Z,"
        "altitudeMsl_ft,longitude_deg,latitude_deg,localGravity_ft_s2,"
        "eulerAngle_deg_Yaw,eulerAngle_deg_Pitch,eulerAngle_deg_Roll,"
        "bodyAngularRateWrtEi_deg_s_Roll,bodyAngularRateWrtEi_deg_s_Pitch,bodyAngularRateWrtEi_deg_s_Yaw,"
        "speedOfSound_ft_s,airDensity_slug_ft3,ambientPressure_lbf_ft2,ambientTemperature_dgR,"
        "aero_bodyForce_lbf_X,aero_bodyForce_lbf_Y,aero_bodyForce_lbf_Z,"
        "aero_bodyMoment_ftlbf_L,aero_bodyMoment_ftlbf_M,aero_bodyMoment_ftlbf_N,"
        "mach,dynamicPressure_lbf_ft2,mass_kg\n");
}

static void write_csv_row(FILE *fp, double t, double y[Y_LEN], const double p[P_LEN], const Slots *s)
{
    RocketModel_Plant_RocketPlant6DOF_refresh_algebraics(t, y, p);
    double r2d = 180.0 / PI;
    double pa2psf = (FT2M * FT2M) / LBF2N;
    double rho2sf = (FT2M * FT2M * FT2M) / SLUG2KG;
    double nm2ftlb = 1.0 / (LBF2N * FT2M);
    fprintf(fp,
        "%.6f,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,"
        "%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,"
        "%.12e,%.12e,%.12e,%.12e,"
        "%.12e,%.12e,%.12e,"
        "%.12e,%.12e,%.12e,"
        "%.12e,%.12e,%.12e,%.12e,"
        "%.12e,%.12e,%.12e,"
        "%.12e,%.12e,%.12e,"
        "%.12e,%.12e,%.12e\n",
        t,
        y[0] / FT2M, y[1] / FT2M, y[2] / FT2M,
        y[s->y_r_ecef] / FT2M, y[s->y_r_ecef + 1] / FT2M, y[s->y_r_ecef + 2] / FT2M,
        y[3] / FT2M, y[4] / FT2M, y[5] / FT2M,
        y[s->y_v_ned] / FT2M, y[s->y_v_ned + 1] / FT2M, y[s->y_v_ned + 2] / FT2M,
        y[s->y_alt] / FT2M, y[s->y_lon], y[s->y_lat], y[s->y_g] / FT2M,
        y[s->y_euler + 2], y[s->y_euler + 1], y[s->y_euler],
        y[10] * r2d, y[11] * r2d, y[12] * r2d,
        y[s->y_a] / FT2M, y[s->y_rho] * rho2sf, y[s->y_P] * pa2psf, y[s->y_T] * 1.8,
        y[s->y_Faero] / LBF2N, y[s->y_Faero + 1] / LBF2N, y[s->y_Faero + 2] / LBF2N,
        y[s->y_Maero] * nm2ftlb, y[s->y_Maero + 1] * nm2ftlb, y[s->y_Maero + 2] * nm2ftlb,
        y[s->y_mach], y[s->y_qbar] * pa2psf, y[13]);
}

static double run_trajectory(double dt, FILE *csv_fp, StagingController *ctrl_out, double y_final[Y_LEN])
{
    Slots s = lookup_slots();
    double y[Y_LEN], y_next[Y_LEN], p[P_LEN];
    StagingController ctrl;
    staging_controller_init(&ctrl);
    init_case17_state(y, p, &s);
    ControlCmd cmd = staging_controller_cmd(&ctrl);
    apply_cmd(p, &s, &cmd);

    const double t_end = 200.0;
    const double out_dt = 0.01;
    double next_out = 0.0;
    double t = 0.0;

    if (csv_fp) {
        write_csv_header(csv_fp);
        write_csv_row(csv_fp, t, y, p, &s);
        next_out = out_dt;
    }

    while (t < t_end - 1e-13) {
        double h = dt;
        if (t + h > t_end) h = t_end - t;
        if (csv_fp && t + h > next_out) h = next_out - t;
        if (h < 1e-14) h = 1e-14;

        double g0 = staging_controller_event_fn(&ctrl, t, y[13]);
        rk4_step(t, h, y, p, y_next);
        double g1 = staging_controller_event_fn(&ctrl, t + h, y_next[13]);

        if (ctrl.phase != PHASE_ORBIT && ((g0 > 0.0 && g1 <= 0.0) || (g0 < 0.0 && g1 >= 0.0))) {
            double h_ev = find_root_step(&ctrl, t, h, y, p, y_next);
            t += h_ev;
            memcpy(y, y_next, sizeof(double) * Y_LEN);
            staging_controller_transition(&ctrl, t, y);
            cmd = staging_controller_cmd(&ctrl);
            apply_cmd(p, &s, &cmd);
        } else {
            t += h;
            memcpy(y, y_next, sizeof(double) * Y_LEN);
        }

        if (csv_fp && t >= next_out - 1e-11) {
            write_csv_row(csv_fp, t, y, p, &s);
            next_out += out_dt;
        }
    }

    if (ctrl_out) *ctrl_out = ctrl;
    if (y_final) memcpy(y_final, y, sizeof(double) * Y_LEN);
    return t;
}

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

int main(int argc, char **argv)
{
    const char *out_csv = (argc > 1) ? argv[1] : "results/case17_c.csv";
    double dt = (argc > 2) ? atof(argv[2]) : 0.002;
    int bench_runs = (argc > 3) ? atoi(argv[3]) : 200;

    FILE *fp = fopen(out_csv, "w");
    if (!fp) {
        perror("fopen");
        return 1;
    }
    StagingController ctrl;
    double y_end[Y_LEN];
    double t_end = run_trajectory(dt, fp, &ctrl, y_end);
    fclose(fp);

    /* Benchmark pure C trajectory without CSV I/O */
    double t0 = now_sec();
    for (int i = 0; i < bench_runs; ++i) {
        run_trajectory(dt, NULL, NULL, NULL);
    }
    double elapsed = now_sec() - t0;
    double per_run_ms = (elapsed / (double)bench_runs) * 1000.0;
    double rtf = 200.0 / (elapsed / (double)bench_runs);

    /* Benchmark single RHS evaluation latency */
    Slots s = lookup_slots();
    double y[Y_LEN], p[P_LEN], out[N_STATE];
    init_case17_state(y, p, &s);
    ControlCmd cmd = {1.0, 0.0, 0.0, {0, 0, 0}, {0, 0, 0}};
    apply_cmd(p, &s, &cmd);
    const int n_rhs = 200000;
    double sink = 0.0;
    double tr0 = now_sec();
    for (int i = 0; i < n_rhs; ++i) {
        RocketModel_Plant_RocketPlant6DOF_derivative_rhs(10.0, y, p, out);
        sink += out[3];
    }
    double tr_el = now_sec() - tr0;
    double ns_per_rhs = (tr_el / (double)n_rhs) * 1e9;

    printf("C runner finished: t_end=%.6f s (dt=%.4f s)\n", t_end, dt);
    printf("  Events: t_bo1=%.9f s, t_stage=%.9f s, t_bo2=%.9f s\n", ctrl.t_bo1, ctrl.t_stage, ctrl.t_bo2);
    printf("  Final ECI [ft]: (%.6f, %.6f, %.6f)\n", y_end[0] / FT2M, y_end[1] / FT2M, y_end[2] / FT2M);
    printf("  Benchmark (%d runs, no I/O): %.4f ms / 200s flight (%.0fx realtime)\n", bench_runs, per_run_ms, rtf);
    printf("  Single RHS latency: %.1f ns/call (sink=%.3e)\n", ns_per_rhs, sink);
    return 0;
}
