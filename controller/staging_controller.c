#include "staging_controller.h"

void staging_controller_init(StagingController *ctrl)
{
    ctrl->phase = PHASE_S1_BURN;
    ctrl->t_bo1 = -1.0;
    ctrl->t_stage = -1.0;
    ctrl->t_bo2 = -1.0;
    ctrl->coast_duration_s = 96.79;
    ctrl->s1_empty_mass_kg = 134000.0;
    ctrl->s2_full_mass_kg  = 99000.0;
    ctrl->s2_empty_mass_kg = 19000.0;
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

int staging_controller_transition(StagingController *ctrl, double t, double *m_io)
{
    switch (ctrl->phase) {
    case PHASE_S1_BURN:
        ctrl->t_bo1 = t;
        *m_io = ctrl->s1_empty_mass_kg;
        ctrl->phase = PHASE_COAST;
        return 1;
    case PHASE_COAST:
        ctrl->t_stage = t;
        *m_io = ctrl->s2_full_mass_kg; /* instantaneous first-stage jettison */
        ctrl->phase = PHASE_S2_BURN;
        return 1;
    case PHASE_S2_BURN:
        ctrl->t_bo2 = t;
        *m_io = ctrl->s2_empty_mass_kg;
        ctrl->phase = PHASE_ORBIT;
        return 1;
    case PHASE_ORBIT:
    default:
        return 0;
    }
}
