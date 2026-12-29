/* Pure-C99 adaptive DOPRI5 ascent & OpenMP Monte Carlo runner for RocketPyPlant6DOF.
 * Thread-safe: no mutable global state; all workspaces are stack-allocated per simulation.
 */
#define _POSIX_C_SOURCE 199309L

#include <math.h>
#include <stddef.h>
#include <string.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "RocketSim_Plant_RocketPyPlant6DOF_ode.h"

#define N_STATE RUMOCA_ROCKETSIM_PLANT_ROCKETPYPLANT6DOF_DERIVATIVE_LEN
#define Y_LEN   RUMOCA_ROCKETSIM_PLANT_ROCKETPYPLANT6DOF_Y_LEN
#define P_LEN   RUMOCA_ROCKETSIM_PLANT_ROCKETPYPLANT6DOF_P_LEN

static const double DEG2RAD  = 3.14159265358979323846 / 180.0;
static const double RE_WGS84 = 6378137.0;
static const double INV_F    = 298.257223563;
static const double OMEGA_E  = 7.292115e-5;
static const double R_SPHERE = 6371007.1809;

typedef struct {
    double lat_deg;
    double lon_deg;
    double elevation_m;
    double rail_length_m;
    double effective_1rl_m;
    double inclination_deg;
    double heading_deg;
    double rail_button_phi_rad;
    double burn_end_s;
    double max_time_s;
    double rtol;
    double atol;
    double max_step_s;
    int use_spherical_earth;
    int n_coast_knots;
    const double *coast_knots;
    int has_air_brakes;
    int ab_override_rocket_drag;
    double ab_ref_area;
    int ab_n_sched;
    const double *ab_sched_t;
    const double *ab_sched_u;
    double ab_t_on;
    double ab_t_off;
    int ab_n_deploy;
    int ab_n_mach;
    const double *ab_deploy_grid;
    const double *ab_mach_grid;
    const double *ab_cd_table; /* row-major [ab_n_deploy * ab_n_mach] */
} RocketPyAscentConfig;

typedef struct {
    double apogee_msl_m;
    double apogee_agl_m;
    double apogee_time_s;
    double apogee_lat_deg;
    double apogee_lon_deg;
    double apogee_east_m;
    double apogee_north_m;
    double out_of_rail_time_s;
    double out_of_rail_vel_m_s;
    double max_speed_m_s;
    double max_vz_m_s;
    double max_az_m_s2;
    double max_mach;
    double solve_wall_s;
    int n_rhs_evals;
    int reached_apogee;
    int status;
} RocketPyAscentSummary;

typedef struct {
    int p_motor_on;
    int p_ext_fx, p_ext_fy, p_ext_fz;
    int p_ext_mx, p_ext_my, p_ext_mz;
    int y_alt, y_lat, y_lon;
    int y_v_ned, y_rho, y_tas, y_mach;
    int y_v_rel_b, y_F_thrust, y_F_drag_nat, y_mass, y_g_eci;
} Slots;

static Slots lookup_slots(void)
{
    Slots s;
    s.p_motor_on   = RocketSim_Plant_RocketPyPlant6DOF_p_slot("motor_on");
    s.p_ext_fx     = RocketSim_Plant_RocketPyPlant6DOF_p_slot("F_aero_ext_bx");
    s.p_ext_fy     = RocketSim_Plant_RocketPyPlant6DOF_p_slot("F_aero_ext_by");
    s.p_ext_fz     = RocketSim_Plant_RocketPyPlant6DOF_p_slot("F_aero_ext_bz");
    s.p_ext_mx     = RocketSim_Plant_RocketPyPlant6DOF_p_slot("M_aero_ext_bx");
    s.p_ext_my     = RocketSim_Plant_RocketPyPlant6DOF_p_slot("M_aero_ext_by");
    s.p_ext_mz     = RocketSim_Plant_RocketPyPlant6DOF_p_slot("M_aero_ext_bz");
    s.y_alt        = RocketSim_Plant_RocketPyPlant6DOF_y_slot("alt_m");
    s.y_lat        = RocketSim_Plant_RocketPyPlant6DOF_y_slot("lat_deg");
    s.y_lon        = RocketSim_Plant_RocketPyPlant6DOF_y_slot("lon_deg");
    s.y_v_ned      = RocketSim_Plant_RocketPyPlant6DOF_y_slot("v_ned");
    s.y_rho        = RocketSim_Plant_RocketPyPlant6DOF_y_slot("rho_kg_m3");
    s.y_tas        = RocketSim_Plant_RocketPyPlant6DOF_y_slot("tas_m_s");
    s.y_mach       = RocketSim_Plant_RocketPyPlant6DOF_y_slot("mach");
    s.y_v_rel_b    = RocketSim_Plant_RocketPyPlant6DOF_y_slot("v_rel_b_out");
    s.y_F_thrust   = RocketSim_Plant_RocketPyPlant6DOF_y_slot("F_thrust_x");
    s.y_F_drag_nat = RocketSim_Plant_RocketPyPlant6DOF_y_slot("F_drag_nat_x");
    s.y_mass       = RocketSim_Plant_RocketPyPlant6DOF_y_slot("mass_kg");
    s.y_g_eci      = RocketSim_Plant_RocketPyPlant6DOF_y_slot("g_eci");
    return s;
}

static double now_monotonic_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1.0e-9 * (double)ts.tv_nsec;
}

static void mat3_mul(const double A[3][3], const double B[3][3], double C[3][3])
{
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
        }
    }
}

static void cross3(const double a[3], const double b[3], double out[3])
{
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

static void lla_to_ecef(double lat_rad, double lon_rad, double alt_m, int spherical, double r_out[3])
{
    double sp = sin(lat_rad), cp = cos(lat_rad);
    double sl = sin(lon_rad), cl = cos(lon_rad);
    if (spherical) {
        double r = R_SPHERE + alt_m;
        r_out[0] = r * cp * cl;
        r_out[1] = r * cp * sl;
        r_out[2] = r * sp;
        return;
    }
    double f = 1.0 / INV_F;
    double e2 = f * (2.0 - f);
    double n = RE_WGS84 / sqrt(1.0 - e2 * sp * sp);
    r_out[0] = (n + alt_m) * cp * cl;
    r_out[1] = (n + alt_m) * cp * sl;
    r_out[2] = (n * (1.0 - e2) + alt_m) * sp;
}

static void ned_to_eci_dcm(double lat_rad, double lon_inertial_rad, double C[3][3])
{
    double sp = sin(lat_rad), cp = cos(lat_rad);
    double sl = sin(lon_inertial_rad), cl = cos(lon_inertial_rad);
    C[0][0] = -sp * cl; C[0][1] = -sl; C[0][2] = -cp * cl;
    C[1][0] = -sp * sl; C[1][1] =  cl; C[1][2] = -cp * sl;
    C[2][0] =  cp;      C[2][1] = 0.0; C[2][2] = -sp;
}

static void launch_attitude_c_nb(double inc_deg, double hdg_deg, double phi_rad, double C_nb[3][3])
{
    double psi = -hdg_deg * DEG2RAD;
    double th  = (inc_deg - 90.0) * DEG2RAD;
    double c_psi = cos(psi), s_psi = sin(psi);
    double c_th  = cos(th),  s_th  = sin(th);
    double c_phi = cos(phi_rad), s_phi = sin(phi_rad);

    double rz_psi[3][3] = {
        {c_psi, -s_psi, 0.0},
        {s_psi,  c_psi, 0.0},
        {0.0,    0.0,   1.0}
    };
    double rx_th[3][3] = {
        {1.0,  0.0,   0.0},
        {0.0,  c_th, -s_th},
        {0.0,  s_th,  c_th}
    };
    double rz_phi[3][3] = {
        {c_phi, -s_phi, 0.0},
        {s_phi,  c_phi, 0.0},
        {0.0,    0.0,   1.0}
    };
    /* P_RP_TO_AERO: (x_b, y_b, z_b) = (z_rp, x_rp, y_rp) */
    double P_rp[3][3] = {
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
        {1.0, 0.0, 0.0}
    };
    /* T_NED_ENU */
    double T_ne[3][3] = {
        {0.0, 1.0,  0.0},
        {1.0, 0.0,  0.0},
        {0.0, 0.0, -1.0}
    };
    double tmp1[3][3], K_enu[3][3], tmp2[3][3];
    mat3_mul(rz_psi, rx_th, tmp1);
    mat3_mul(tmp1, rz_phi, K_enu);
    mat3_mul(T_ne, K_enu, tmp2);
    mat3_mul(tmp2, P_rp, C_nb);
}

static void dcm_to_quat(const double C[3][3], double q[4])
{
    double tr = C[0][0] + C[1][1] + C[2][2];
    if (tr > 0.0) {
        double s = sqrt(tr + 1.0) * 2.0;
        q[0] = 0.25 * s;
        q[1] = (C[2][1] - C[1][2]) / s;
        q[2] = (C[0][2] - C[2][0]) / s;
        q[3] = (C[1][0] - C[0][1]) / s;
    } else if (C[0][0] > C[1][1] && C[0][0] > C[2][2]) {
        double s = sqrt(1.0 + C[0][0] - C[1][1] - C[2][2]) * 2.0;
        q[0] = (C[2][1] - C[1][2]) / s;
        q[1] = 0.25 * s;
        q[2] = (C[0][1] + C[1][0]) / s;
        q[3] = (C[0][2] + C[2][0]) / s;
    } else if (C[1][1] > C[2][2]) {
        double s = sqrt(1.0 + C[1][1] - C[0][0] - C[2][2]) * 2.0;
        q[0] = (C[0][2] - C[2][0]) / s;
        q[1] = (C[0][1] + C[1][0]) / s;
        q[2] = 0.25 * s;
        q[3] = (C[1][2] + C[2][1]) / s;
    } else {
        double s = sqrt(1.0 + C[2][2] - C[0][0] - C[1][1]) * 2.0;
        q[0] = (C[1][0] - C[0][1]) / s;
        q[1] = (C[0][2] + C[2][0]) / s;
        q[2] = (C[1][2] + C[2][1]) / s;
        q[3] = 0.25 * s;
    }
    double n = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (n > 0.0) {
        for (int i = 0; i < 4; ++i) q[i] /= n;
    }
}

static void quat_to_dcm(const double q[4], double C[3][3])
{
    double n = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    double inv = (n > 0.0) ? (1.0 / n) : 1.0;
    double w = q[0] * inv, x = q[1] * inv, y = q[2] * inv, z = q[3] * inv;
    C[0][0] = 1.0 - 2.0 * (y * y + z * z);
    C[0][1] = 2.0 * (x * y - w * z);
    C[0][2] = 2.0 * (x * z + w * y);
    C[1][0] = 2.0 * (x * y + w * z);
    C[1][1] = 1.0 - 2.0 * (x * x + z * z);
    C[1][2] = 2.0 * (y * z - w * x);
    C[2][0] = 2.0 * (x * z - w * y);
    C[2][1] = 2.0 * (y * z + w * x);
    C[2][2] = 1.0 - 2.0 * (x * x + y * y);
}

static void normalize_quat(double x[N_STATE])
{
    double n = sqrt(x[6] * x[6] + x[7] * x[7] + x[8] * x[8] + x[9] * x[9]);
    if (n > 0.0) {
        double inv = 1.0 / n;
        x[6] *= inv;
        x[7] *= inv;
        x[8] *= inv;
        x[9] *= inv;
    }
}

static double interp1d_clamped(int n, const double *xs, const double *ys, double x)
{
    if (n <= 0) return 0.0;
    if (n == 1 || x <= xs[0]) return ys[0];
    if (x >= xs[n - 1]) return ys[n - 1];
    int lo = 0, hi = n - 1;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (xs[mid] <= x) lo = mid;
        else hi = mid;
    }
    double dx = xs[hi] - xs[lo];
    double f = (dx > 0.0) ? (x - xs[lo]) / dx : 0.0;
    return ys[lo] + f * (ys[hi] - ys[lo]);
}

static double interp2d_clamped(
    int nx, const double *xs,
    int ny, const double *ys,
    const double *grid, double x, double y)
{
    if (nx <= 0 || ny <= 0) return 0.0;
    int ix0 = 0, ix1 = 0;
    double fx = 0.0;
    if (x <= xs[0] || nx == 1) {
        ix0 = ix1 = 0;
    } else if (x >= xs[nx - 1]) {
        ix0 = ix1 = nx - 1;
    } else {
        int lo = 0, hi = nx - 1;
        while (hi - lo > 1) {
            int mid = (lo + hi) >> 1;
            if (xs[mid] <= x) lo = mid;
            else hi = mid;
        }
        ix0 = lo; ix1 = hi;
        double dx = xs[hi] - xs[lo];
        fx = (dx > 0.0) ? (x - xs[lo]) / dx : 0.0;
    }
    int iy0 = 0, iy1 = 0;
    double fy = 0.0;
    if (y <= ys[0] || ny == 1) {
        iy0 = iy1 = 0;
    } else if (y >= ys[ny - 1]) {
        iy0 = iy1 = ny - 1;
    } else {
        int lo = 0, hi = ny - 1;
        while (hi - lo > 1) {
            int mid = (lo + hi) >> 1;
            if (ys[mid] <= y) lo = mid;
            else hi = mid;
        }
        iy0 = lo; iy1 = hi;
        double dy = ys[hi] - ys[lo];
        fy = (dy > 0.0) ? (y - ys[lo]) / dy : 0.0;
    }
    double v00 = grid[ix0 * ny + iy0];
    double v01 = grid[ix0 * ny + iy1];
    double v10 = grid[ix1 * ny + iy0];
    double v11 = grid[ix1 * ny + iy1];
    double v0 = v00 + fy * (v01 - v00);
    double v1 = v10 + fy * (v11 - v10);
    return v0 + fx * (v1 - v0);
}

static void rail_state_from_sv(
    double t, double s, double v_s,
    const double r_pad[3], const double C_in0[3][3], const double C_nb0[3][3],
    double x_out[N_STATE])
{
    double u_nose_ned[3] = {C_nb0[0][0], C_nb0[1][0], C_nb0[2][0]};
    double r0[3];
    for (int i = 0; i < 3; ++i) {
        r0[i] = r_pad[i]
            + C_in0[i][0] * (u_nose_ned[0] * s)
            + C_in0[i][1] * (u_nose_ned[1] * s)
            + C_in0[i][2] * (u_nose_ned[2] * s);
    }
    double ang = OMEGA_E * t;
    double c = cos(ang), sn = sin(ang);
    double Rz[3][3] = {
        { c, -sn, 0.0},
        {sn,   c, 0.0},
        {0.0, 0.0, 1.0}
    };
    double r_eci[3] = {
        Rz[0][0] * r0[0] + Rz[0][1] * r0[1],
        Rz[1][0] * r0[0] + Rz[1][1] * r0[1],
        r0[2]
    };
    double C_in[3][3], C_ib[3][3];
    mat3_mul(Rz, C_in0, C_in);
    mat3_mul(C_in, C_nb0, C_ib);

    double v_rel_eci[3];
    for (int i = 0; i < 3; ++i) {
        v_rel_eci[i] = C_in[i][0] * (u_nose_ned[0] * v_s)
            + C_in[i][1] * (u_nose_ned[1] * v_s)
            + C_in[i][2] * (u_nose_ned[2] * v_s);
    }
    double omega_e_vec[3] = {0.0, 0.0, OMEGA_E};
    double cor[3];
    cross3(omega_e_vec, r_eci, cor);

    for (int i = 0; i < 3; ++i) {
        x_out[i] = r_eci[i];
        x_out[3 + i] = v_rel_eci[i] + cor[i];
    }
    dcm_to_quat(C_ib, &x_out[6]);
    for (int i = 0; i < 3; ++i) {
        x_out[10 + i] = C_ib[2][i] * OMEGA_E;
    }
}

static void zero_ext_wrench(double p[P_LEN], const Slots *s)
{
    p[s->p_ext_fx] = 0.0;
    p[s->p_ext_fy] = 0.0;
    p[s->p_ext_fz] = 0.0;
    p[s->p_ext_mx] = 0.0;
    p[s->p_ext_my] = 0.0;
    p[s->p_ext_mz] = 0.0;
}

static int eval_rhs_with_ab(
    double t, const double x[N_STATE], double motor_on,
    double p_work[P_LEN], double y_buf[Y_LEN],
    const Slots *s, const RocketPyAscentConfig *cfg,
    double dx_out[N_STATE], int *n_rhs_evals)
{
    p_work[s->p_motor_on] = motor_on;
    zero_ext_wrench(p_work, s);
    memcpy(y_buf, x, sizeof(double) * N_STATE);

    if (cfg->has_air_brakes && cfg->ab_n_sched > 0
        && cfg->ab_n_deploy > 0 && cfg->ab_n_mach > 0
        && t >= cfg->ab_t_on && t < cfg->ab_t_off) {
        double deploy = interp1d_clamped(cfg->ab_n_sched, cfg->ab_sched_t, cfg->ab_sched_u, t);
        if (deploy < 0.0) deploy = 0.0;
        if (deploy > 1.0) deploy = 1.0;
        if (deploy > 0.0) {
            int rc_ref = RocketSim_Plant_RocketPyPlant6DOF_refresh_algebraics(t, y_buf, p_work);
            if (rc_ref != 0) return rc_ref;
            double rho = y_buf[s->y_rho];
            double tas = y_buf[s->y_tas];
            double mach = y_buf[s->y_mach];
            double vx_rel = y_buf[s->y_v_rel_b];
            double f_drag_nat = y_buf[s->y_F_drag_nat];
            double cd_ab = interp2d_clamped(
                cfg->ab_n_deploy, cfg->ab_deploy_grid,
                cfg->ab_n_mach, cfg->ab_mach_grid,
                cfg->ab_cd_table, deploy, mach);
            double f_ab_x = -0.5 * rho * tas * vx_rel * cfg->ab_ref_area * cd_ab;
            p_work[s->p_ext_fx] = cfg->ab_override_rocket_drag ? (f_ab_x - f_drag_nat) : f_ab_x;
        }
    }

    int rc = RocketSim_Plant_RocketPyPlant6DOF_derivative_rhs(t, y_buf, p_work, dx_out);
    (*n_rhs_evals)++;
    return rc;
}

/* Single Dormand-Prince 5(4) FSAL trial step from (t, x, k1) with step h. */
static int dopri5_step(
    double t, double h, const double x[N_STATE], const double k1[N_STATE],
    double motor_on, double p_work[P_LEN], double y_buf[Y_LEN],
    const Slots *s, const RocketPyAscentConfig *cfg,
    double x_next[N_STATE], double k7[N_STATE], double x_err[N_STATE], int *n_rhs_evals)
{
    double xt[N_STATE];
    double k2[N_STATE], k3[N_STATE], k4[N_STATE], k5[N_STATE], k6[N_STATE];
    int rc;

    for (int i = 0; i < N_STATE; ++i)
        xt[i] = x[i] + h * (0.2 * k1[i]);
    if ((rc = eval_rhs_with_ab(t + 0.2 * h, xt, motor_on, p_work, y_buf, s, cfg, k2, n_rhs_evals)) != 0)
        return rc;

    for (int i = 0; i < N_STATE; ++i)
        xt[i] = x[i] + h * ((3.0 / 40.0) * k1[i] + (9.0 / 40.0) * k2[i]);
    if ((rc = eval_rhs_with_ab(t + 0.3 * h, xt, motor_on, p_work, y_buf, s, cfg, k3, n_rhs_evals)) != 0)
        return rc;

    for (int i = 0; i < N_STATE; ++i)
        xt[i] = x[i] + h * ((44.0 / 45.0) * k1[i] - (56.0 / 15.0) * k2[i] + (32.0 / 9.0) * k3[i]);
    if ((rc = eval_rhs_with_ab(t + 0.8 * h, xt, motor_on, p_work, y_buf, s, cfg, k4, n_rhs_evals)) != 0)
        return rc;

    for (int i = 0; i < N_STATE; ++i)
        xt[i] = x[i] + h * (
            (19372.0 / 6561.0) * k1[i]
            - (25360.0 / 2187.0) * k2[i]
            + (64448.0 / 6561.0) * k3[i]
            - (212.0 / 729.0) * k4[i]);
    if ((rc = eval_rhs_with_ab(t + (8.0 / 9.0) * h, xt, motor_on, p_work, y_buf, s, cfg, k5, n_rhs_evals)) != 0)
        return rc;

    for (int i = 0; i < N_STATE; ++i)
        xt[i] = x[i] + h * (
            (9017.0 / 3168.0) * k1[i]
            - (355.0 / 33.0) * k2[i]
            + (46732.0 / 5247.0) * k3[i]
            + (49.0 / 176.0) * k4[i]
            - (5103.0 / 18656.0) * k5[i]);
    if ((rc = eval_rhs_with_ab(t + h, xt, motor_on, p_work, y_buf, s, cfg, k6, n_rhs_evals)) != 0)
        return rc;

    for (int i = 0; i < N_STATE; ++i)
        x_next[i] = x[i] + h * (
            (35.0 / 384.0) * k1[i]
            + (500.0 / 1113.0) * k3[i]
            + (125.0 / 192.0) * k4[i]
            - (2187.0 / 6784.0) * k5[i]
            + (11.0 / 84.0) * k6[i]);
    if ((rc = eval_rhs_with_ab(t + h, x_next, motor_on, p_work, y_buf, s, cfg, k7, n_rhs_evals)) != 0)
        return rc;

    static const double e1 =  71.0 / 57600.0;
    static const double e3 = -71.0 / 16695.0;
    static const double e4 =  71.0 / 1920.0;
    static const double e5 = -17253.0 / 339200.0;
    static const double e6 =  22.0 / 525.0;
    static const double e7 = -1.0 / 40.0;
    for (int i = 0; i < N_STATE; ++i) {
        x_err[i] = h * (e1 * k1[i] + e3 * k3[i] + e4 * k4[i] + e5 * k5[i] + e6 * k6[i] + e7 * k7[i]);
    }
    return 0;
}

static void ecef_to_lat_lon_fast(const double r_ecef[3], int spherical, double *lat_rad, double *lon_rad)
{
    double x = r_ecef[0], y = r_ecef[1], z = r_ecef[2];
    double p = sqrt(x * x + y * y);
    *lon_rad = atan2(y, x);
    if (spherical) {
        *lat_rad = atan2(z, p);
        return;
    }
    /* One-step Bowring formula (exact to < 1e-12 rad at rocket altitudes). */
    double f = 1.0 / INV_F;
    double b = RE_WGS84 * (1.0 - f);
    double e2 = f * (2.0 - f);
    double ep2 = (RE_WGS84 * RE_WGS84 - b * b) / (b * b);
    double theta = atan2(z * RE_WGS84, p * b);
    double st = sin(theta), ct = cos(theta);
    *lat_rad = atan2(z + ep2 * b * st * st * st, p - e2 * RE_WGS84 * ct * ct * ct);
}

static void eci_to_lat_lon_i(double t, const double r_eci[3], int spherical, double *lat_rad, double *lon_inertial_rad)
{
    double ang = OMEGA_E * t;
    double c = cos(ang), sn = sin(ang);
    double r_ecef[3] = {
        c * r_eci[0] + sn * r_eci[1],
        -sn * r_eci[0] + c * r_eci[1],
        r_eci[2]
    };
    double lon_e;
    ecef_to_lat_lon_fast(r_ecef, spherical, lat_rad, &lon_e);
    *lon_inertial_rad = lon_e + ang;
}

static double eval_v_up_fast(double t, const double x[N_STATE], int spherical)
{
    double r_eci[3] = {x[0], x[1], x[2]};
    double lat_rad, lon_i;
    eci_to_lat_lon_i(t, r_eci, spherical, &lat_rad, &lon_i);
    double cp = cos(lat_rad), sp = sin(lat_rad);
    double cl = cos(lon_i), sl = sin(lon_i);
    /* u_up_eci = -C_in[:, 2] = [cp*cl, cp*sl, sp] */
    double v_rel_x = x[3] + OMEGA_E * r_eci[1];
    double v_rel_y = x[4] - OMEGA_E * r_eci[0];
    double v_rel_z = x[5];
    return cp * cl * v_rel_x + cp * sl * v_rel_y + sp * v_rel_z;
}

static void update_telemetry_peaks_fast(
    double t, const double x[N_STATE], const double dx[N_STATE],
    double motor_on, double p_work[P_LEN], double y_buf[Y_LEN],
    const Slots *s, int spherical, RocketPyAscentSummary *out)
{
    double omega_e_vec[3] = {0.0, 0.0, OMEGA_E};
    double r_eci[3] = {x[0], x[1], x[2]};
    double v_eci[3] = {x[3], x[4], x[5]};
    double wxr[3], v_rel[3], wxv[3], wxwx_r[3], a_rel[3];
    cross3(omega_e_vec, r_eci, wxr);
    for (int i = 0; i < 3; ++i) v_rel[i] = v_eci[i] - wxr[i];
    double spd = sqrt(v_rel[0] * v_rel[0] + v_rel[1] * v_rel[1] + v_rel[2] * v_rel[2]);

    double lat_rad, lon_i;
    eci_to_lat_lon_i(t, r_eci, spherical, &lat_rad, &lon_i);
    double cp = cos(lat_rad), sp = sin(lat_rad);
    double cl = cos(lon_i), sl = sin(lon_i);
    double up_x = cp * cl, up_y = cp * sl, up_z = sp;
    double vz = up_x * v_rel[0] + up_y * v_rel[1] + up_z * v_rel[2];

    cross3(omega_e_vec, v_rel, wxv);
    cross3(omega_e_vec, wxr, wxwx_r);
    for (int i = 0; i < 3; ++i) a_rel[i] = dx[3 + i] - 2.0 * wxv[i] - wxwx_r[i];
    double az = up_x * a_rel[0] + up_y * a_rel[1] + up_z * a_rel[2];

    if (spd > out->max_speed_m_s) {
        out->max_speed_m_s = spd;
        /* Only call refresh_algebraics on new peak-speed steps (~10-30x per flight) for max_mach. */
        p_work[s->p_motor_on] = motor_on;
        memcpy(y_buf, x, sizeof(double) * N_STATE);
        RocketSim_Plant_RocketPyPlant6DOF_refresh_algebraics(t, y_buf, p_work);
        if (y_buf[s->y_mach] > out->max_mach) out->max_mach = y_buf[s->y_mach];
    }
    if (vz > out->max_vz_m_s) out->max_vz_m_s = vz;
    if (az > out->max_az_m_s2) out->max_az_m_s2 = az;
}

static int integrate_segment(
    double *t_io, double x_io[N_STATE], double t_end, double t_min_event,
    double motor_on, double h_max,
    double p_work[P_LEN], double y_buf[Y_LEN],
    const Slots *s, const RocketPyAscentConfig *cfg,
    RocketPyAscentSummary *out, int *reached_apogee)
{
    double t = *t_io;
    if (t >= t_end - 1.0e-12) return 0;

    double k1[N_STATE], k7[N_STATE], x_next[N_STATE], x_err[N_STATE];
    int rc = eval_rhs_with_ab(t, x_io, motor_on, p_work, y_buf, s, cfg, k1, &out->n_rhs_evals);
    if (rc != 0) return rc;

    double v_up_prev = eval_v_up_fast(t, x_io, cfg->use_spherical_earth);
    update_telemetry_peaks_fast(t, x_io, k1, motor_on, p_work, y_buf, s, cfg->use_spherical_earth, out);

    double h = fmin(h_max, 0.01);
    if (h > t_end - t) h = t_end - t;

    const int max_steps = 50000;
    const double h_min = 1.0e-9;

    for (int step = 0; step < max_steps; ++step) {
        if (t >= t_end - 1.0e-12) break;
        if (t + h > t_end) h = t_end - t;
        if (h < h_min) h = t_end - t;

        rc = dopri5_step(t, h, x_io, k1, motor_on, p_work, y_buf, s, cfg, x_next, k7, x_err, &out->n_rhs_evals);
        if (rc != 0) return rc;

        double err_sq = 0.0;
        for (int i = 0; i < N_STATE; ++i) {
            double sc = cfg->atol + cfg->rtol * fmax(fabs(x_io[i]), fabs(x_next[i]));
            double r = x_err[i] / sc;
            err_sq += r * r;
        }
        double err = sqrt(err_sq / (double)N_STATE);

        if (err <= 1.0 || h <= h_min) {
            double t_prev = t;
            double x_prev[N_STATE];
            memcpy(x_prev, x_io, sizeof(double) * N_STATE);

            double t_next = t + h;
            double v_up_next = eval_v_up_fast(t_next, x_next, cfg->use_spherical_earth);

            if (t_next > t_min_event && v_up_prev > 0.0 && v_up_next <= 0.0) {
                /* Bisect within [0, h] to locate exact apogee v_up = 0. */
                double lo = 0.0, hi = h;
                double x_mid[N_STATE], k7_mid[N_STATE], err_mid[N_STATE];
                for (int it = 0; it < 40; ++it) {
                    double mid = 0.5 * (lo + hi);
                    rc = dopri5_step(
                        t_prev, mid, x_prev, k1, motor_on, p_work, y_buf, s, cfg,
                        x_mid, k7_mid, err_mid, &out->n_rhs_evals);
                    if (rc != 0) return rc;
                    double vm = eval_v_up_fast(t_prev + mid, x_mid, cfg->use_spherical_earth);
                    if (vm > 0.0) lo = mid;
                    else hi = mid;
                    if (hi - lo < 1.0e-10) break;
                }
                double h_root = 0.5 * (lo + hi);
                rc = dopri5_step(
                    t_prev, h_root, x_prev, k1, motor_on, p_work, y_buf, s, cfg,
                    x_mid, k7_mid, err_mid, &out->n_rhs_evals);
                if (rc != 0) return rc;
                normalize_quat(x_mid);
                memcpy(x_io, x_mid, sizeof(double) * N_STATE);
                *t_io = t_prev + h_root;
                update_telemetry_peaks_fast(*t_io, x_io, k7_mid, motor_on, p_work, y_buf, s, cfg->use_spherical_earth, out);
                *reached_apogee = 1;
                return 0;
            }

            normalize_quat(x_next);
            t = t_next;
            memcpy(x_io, x_next, sizeof(double) * N_STATE);
            memcpy(k1, k7, sizeof(double) * N_STATE);
            v_up_prev = v_up_next;
            update_telemetry_peaks_fast(t, x_io, k1, motor_on, p_work, y_buf, s, cfg->use_spherical_earth, out);

            double factor = (err == 0.0) ? 5.0 : (0.9 * pow(err, -0.2));
            if (factor < 0.2) factor = 0.2;
            if (factor > 5.0) factor = 5.0;
            h = fmin(h_max, h * factor);
        } else {
            double factor = 0.9 * pow(err, -0.25);
            if (factor < 0.2) factor = 0.2;
            if (factor > 0.8) factor = 0.8;
            h = fmax(h_min, h * factor);
        }
    }

    *t_io = t;
    return (t >= t_end - 1.0e-9) ? 0 : -2;
}

int rocketpy_c_p_len(void)
{
    return P_LEN;
}

int rocketpy_c_max_threads(void)
{
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

static int run_ascent_with_slots(
    const double *p_base,
    const RocketPyAscentConfig *cfg,
    const Slots *s,
    RocketPyAscentSummary *out)
{
    memset(out, 0, sizeof(*out));

    double p_work[P_LEN];
    double y_buf[Y_LEN];
    memcpy(p_work, p_base, sizeof(double) * P_LEN);

    double t0 = now_monotonic_s();

    double lat0 = cfg->lat_deg * DEG2RAD;
    double lon0 = cfg->lon_deg * DEG2RAD;
    double r_pad[3], C_in0[3][3], C_nb0[3][3];
    lla_to_ecef(lat0, lon0, cfg->elevation_m, cfg->use_spherical_earth, r_pad);
    ned_to_eci_dcm(lat0, lon0, C_in0);
    launch_attitude_c_nb(cfg->inclination_deg, cfg->heading_deg, cfg->rail_button_phi_rad, C_nb0);
    double u_nose_up = -C_nb0[2][0];

    /* 1-D kinematic rail departure matching RumocaAscentFlight._run_rail_phase */
    double t_cur = 0.0;
    double s_cur = 0.0;
    double v_cur = 0.0;
    double x_cur[N_STATE];
    zero_ext_wrench(p_work, s);

    if (cfg->effective_1rl_m > 0.0) {
        const double dt_rail = 0.002;
        const double t_limit = fmax(cfg->burn_end_s, 10.0);
        while (s_cur < cfg->effective_1rl_m && t_cur < t_limit) {
            double h = fmin(dt_rail, t_limit - t_cur);
            double v_st[4], a_st[4];
            double s_offs[4] = {0.0, 0.5 * h, 0.5 * h, h};
            double t_offs[4] = {0.0, 0.5 * h, 0.5 * h, h};
            for (int k = 0; k < 4; ++k) {
                double tk = t_cur + t_offs[k];
                double sk = (k == 0) ? s_cur : (s_cur + s_offs[k] * v_st[k - 1]);
                double vk = (k == 0) ? v_cur : fmax(0.0, v_cur + s_offs[k] * a_st[k - 1]);
                v_st[k] = vk;
                p_work[s->p_motor_on] = (tk < cfg->burn_end_s) ? 1.0 : 0.0;
                double xr[N_STATE];
                rail_state_from_sv(tk, sk, vk, r_pad, C_in0, C_nb0, xr);
                memcpy(y_buf, xr, sizeof(double) * N_STATE);
                RocketSim_Plant_RocketPyPlant6DOF_refresh_algebraics(tk, y_buf, p_work);
                double m_cur = fmax(y_buf[s->y_mass], 1.0e-6);
                double ft = y_buf[s->y_F_thrust];
                double fd = y_buf[s->y_F_drag_nat];
                double C_ib[3][3];
                quat_to_dcm(&xr[6], C_ib);
                double g_axial = -(y_buf[s->y_g_eci] * C_ib[0][0]
                    + y_buf[s->y_g_eci + 1] * C_ib[1][0]
                    + y_buf[s->y_g_eci + 2] * C_ib[2][0]);
                double a_raw = (ft + fd) / m_cur - g_axial;
                a_st[k] = (vk <= 0.0 && a_raw <= 0.0) ? 0.0 : a_raw;
                if (u_nose_up * a_st[k] > out->max_az_m_s2) {
                    out->max_az_m_s2 = u_nose_up * a_st[k];
                }
            }
            double v_next = fmax(0.0, v_cur + (h / 6.0) * (a_st[0] + 2.0 * a_st[1] + 2.0 * a_st[2] + a_st[3]));
            double s_next = s_cur + (h / 6.0) * (v_st[0] + 2.0 * v_st[1] + 2.0 * v_st[2] + v_st[3]);
            if (s_next >= cfg->effective_1rl_m && s_next > s_cur) {
                double frac = (cfg->effective_1rl_m - s_cur) / (s_next - s_cur);
                t_cur += frac * h;
                v_cur += frac * (v_next - v_cur);
                s_cur = cfg->effective_1rl_m;
                break;
            }
            t_cur += h;
            s_cur = s_next;
            v_cur = v_next;
        }
    }

    rail_state_from_sv(t_cur, s_cur, v_cur, r_pad, C_in0, C_nb0, x_cur);
    out->out_of_rail_time_s = t_cur;
    out->out_of_rail_vel_m_s = v_cur;

    int reached_apogee = 0;
    int rc = 0;
    double h_max_seg1 = fmin(cfg->max_step_s, 0.05);

    /* Segment 1: Powered ascent [t_rail, burn_end_s] */
    if (t_cur < cfg->burn_end_s && t_cur < cfg->max_time_s) {
        double t_seg_end = fmin(cfg->burn_end_s, cfg->max_time_s);
        rc = integrate_segment(
            &t_cur, x_cur, t_seg_end, t_cur + 0.1, 1.0, h_max_seg1,
            p_work, y_buf, s, cfg, out, &reached_apogee);
        if (rc != 0) {
            out->status = rc;
            out->solve_wall_s = now_monotonic_s() - t0;
            return rc;
        }
    }

    /* Segment 2+: Unpowered coast split at optional coast_knots */
    double t_coast_start = t_cur;
    for (int k = 0; k < cfg->n_coast_knots && !reached_apogee; ++k) {
        double tk = cfg->coast_knots[k];
        if (tk <= t_cur + 1.0e-9) continue;
        if (tk >= cfg->max_time_s) break;
        rc = integrate_segment(
            &t_cur, x_cur, tk, t_coast_start + 0.05, 0.0, cfg->max_step_s,
            p_work, y_buf, s, cfg, out, &reached_apogee);
        if (rc != 0) {
            out->status = rc;
            out->solve_wall_s = now_monotonic_s() - t0;
            return rc;
        }
    }
    if (!reached_apogee && t_cur < cfg->max_time_s - 1.0e-12) {
        rc = integrate_segment(
            &t_cur, x_cur, cfg->max_time_s, t_coast_start + 0.05, 0.0, cfg->max_step_s,
            p_work, y_buf, s, cfg, out, &reached_apogee);
        if (rc != 0) {
            out->status = rc;
            out->solve_wall_s = now_monotonic_s() - t0;
            return rc;
        }
    }

    /* Final state / apogee summary */
    zero_ext_wrench(p_work, s);
    p_work[s->p_motor_on] = (t_cur < cfg->burn_end_s) ? 1.0 : 0.0;
    memcpy(y_buf, x_cur, sizeof(double) * N_STATE);
    RocketSim_Plant_RocketPyPlant6DOF_refresh_algebraics(t_cur, y_buf, p_work);

    out->apogee_msl_m = y_buf[s->y_alt];
    out->apogee_agl_m = y_buf[s->y_alt] - cfg->elevation_m;
    out->apogee_time_s = t_cur;
    out->apogee_lat_deg = y_buf[s->y_lat];
    out->apogee_lon_deg = y_buf[s->y_lon];
    out->reached_apogee = reached_apogee;

    double r_apo[3];
    lla_to_ecef(
        out->apogee_lat_deg * DEG2RAD,
        out->apogee_lon_deg * DEG2RAD,
        cfg->elevation_m,
        cfg->use_spherical_earth,
        r_apo);
    double dr[3] = {r_apo[0] - r_pad[0], r_apo[1] - r_pad[1], r_apo[2] - r_pad[2]};
    out->apogee_north_m = C_in0[0][0] * dr[0] + C_in0[1][0] * dr[1] + C_in0[2][0] * dr[2];
    out->apogee_east_m  = C_in0[0][1] * dr[0] + C_in0[1][1] * dr[1] + C_in0[2][1] * dr[2];

    out->solve_wall_s = now_monotonic_s() - t0;
    out->status = 0;
    return 0;
}

int rocketpy_c_run_ascent(
    const double *p_base,
    const RocketPyAscentConfig *cfg,
    RocketPyAscentSummary *out)
{
    const Slots s = lookup_slots();
    return run_ascent_with_slots(p_base, cfg, &s, out);
}

double rocketpy_c_run_monte_carlo(
    int n_sims,
    const double *p_batch,
    const RocketPyAscentConfig *cfgs,
    int n_threads,
    RocketPyAscentSummary *summaries)
{
    const Slots s = lookup_slots();
    double t0 = now_monotonic_s();
    if (n_threads == 1) {
        for (int i = 0; i < n_sims; ++i) {
            run_ascent_with_slots(&p_batch[(size_t)i * (size_t)P_LEN], &cfgs[i], &s, &summaries[i]);
        }
    } else {
#ifdef _OPENMP
        int nt = (n_threads > 0) ? n_threads : omp_get_max_threads();
        #pragma omp parallel for schedule(dynamic, 4) num_threads(nt)
        for (int i = 0; i < n_sims; ++i) {
            run_ascent_with_slots(&p_batch[(size_t)i * (size_t)P_LEN], &cfgs[i], &s, &summaries[i]);
        }
#else
        for (int i = 0; i < n_sims; ++i) {
            run_ascent_with_slots(&p_batch[(size_t)i * (size_t)P_LEN], &cfgs[i], &s, &summaries[i]);
        }
#endif
    }
    return now_monotonic_s() - t0;
}
