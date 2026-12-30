#include "staging_controller.h"
#include "gnc_params.h"

void staging_controller_init(StagingController *ctrl)
{
    ctrl->phase = PHASE_S1_BURN;
    ctrl->t_bo1 = -1.0;
    ctrl->t_stage = -1.0;
    ctrl->t_bo2 = -1.0;
    ctrl->coast_duration_s = GNC_COAST_DURATION_S;
    ctrl->s1_empty_mass_kg = GNC_S1_M_EMPTY;
    ctrl->s2_full_mass_kg  = GNC_S2_M_FULL;
    ctrl->s2_empty_mass_kg = GNC_S2_M_EMPTY;
    ctrl->delta_xcg_stage_m = GNC_DELTA_XCG_STAGE_M; /* forward along +x_b */
}

ControlCmd staging_controller_cmd(const StagingController *ctrl)
{
    ControlCmd cmd = {0.0, 0.0, 0.0, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    switch (ctrl->phase) {
    case PHASE_S1_BURN:
        cmd.stage1_cmd = 1.0;
        cmd.stage2_cmd = 0.0;
        cmd.staged_cmd = 0.0;
        break;
    case PHASE_COAST:
        cmd.stage1_cmd = 0.0;
        cmd.stage2_cmd = 0.0;
        cmd.staged_cmd = 0.0;
        break;
    case PHASE_S2_BURN:
        cmd.stage1_cmd = 0.0;
        cmd.stage2_cmd = 1.0;
        cmd.staged_cmd = 1.0;
        break;
    case PHASE_ORBIT:
    default:
        cmd.stage1_cmd = 0.0;
        cmd.stage2_cmd = 0.0;
        cmd.staged_cmd = 1.0;
        break;
    }
    /* Ideal unlimited zero-lag wrench hook (zero for unguided NESC Case 17). */
    return cmd;
}

double staging_controller_event_fn(const StagingController *ctrl, double t, double m)
{
    switch (ctrl->phase) {
    case PHASE_S1_BURN:
        return m - ctrl->s1_empty_mass_kg;
    case PHASE_COAST:
        return (ctrl->t_bo1 + ctrl->coast_duration_s) - t;
    case PHASE_S2_BURN:
        return m - ctrl->s2_empty_mass_kg;
    case PHASE_ORBIT:
    default:
        return 1.0;
    }
}

static void quat_rotate_vec(const double q[4], const double v[3], double out[3])
{
    double w = q[0], x = q[1], y = q[2], z = q[3];
    double c00 = 1.0 - 2.0 * (y * y + z * z);
    double c01 = 2.0 * (x * y - w * z);
    double c02 = 2.0 * (x * z + w * y);
    double c10 = 2.0 * (x * y + w * z);
    double c11 = 1.0 - 2.0 * (x * x + z * z);
    double c12 = 2.0 * (y * z - w * x);
    double c20 = 2.0 * (x * z - w * y);
    double c21 = 2.0 * (y * z + w * x);
    double c22 = 1.0 - 2.0 * (x * x + y * y);
    out[0] = c00 * v[0] + c01 * v[1] + c02 * v[2];
    out[1] = c10 * v[0] + c11 * v[1] + c12 * v[2];
    out[2] = c20 * v[0] + c21 * v[1] + c22 * v[2];
}

int staging_controller_transition(StagingController *ctrl, double t, double y_state[14])
{
    switch (ctrl->phase) {
    case PHASE_S1_BURN:
        ctrl->t_bo1 = t;
        y_state[13] = ctrl->s1_empty_mass_kg;
        ctrl->phase = PHASE_COAST;
        return 1;
    case PHASE_COAST: {
        ctrl->t_stage = t;
        /* Shift tracked CM forward along +x_b upon first-stage jettison */
        double dr_b[3] = {ctrl->delta_xcg_stage_m, 0.0, 0.0};
        double dv_b[3] = {
            0.0,
             y_state[12] * ctrl->delta_xcg_stage_m,
            -y_state[11] * ctrl->delta_xcg_stage_m
        };
        double dr_eci[3], dv_eci[3];
        quat_rotate_vec(&y_state[6], dr_b, dr_eci);
        quat_rotate_vec(&y_state[6], dv_b, dv_eci);
        for (int i = 0; i < 3; ++i) {
            y_state[i] += dr_eci[i];
            y_state[3 + i] += dv_eci[i];
        }
        y_state[13] = ctrl->s2_full_mass_kg;
        ctrl->phase = PHASE_S2_BURN;
        return 1;
    }
    case PHASE_S2_BURN:
        ctrl->t_bo2 = t;
        y_state[13] = ctrl->s2_empty_mass_kg;
        ctrl->phase = PHASE_ORBIT;
        return 1;
    case PHASE_ORBIT:
    default:
        return 0;
    }
}
