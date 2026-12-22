#ifndef ROCKET_STAGING_CONTROLLER_H
#define ROCKET_STAGING_CONTROLLER_H

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    PHASE_S1_BURN = 0,
    PHASE_COAST   = 1,
    PHASE_S2_BURN = 2,
    PHASE_ORBIT   = 3
} FlightPhase;

typedef struct {
    double stage1_cmd;
    double stage2_cmd;
    double staged_cmd;
    double F_ctrl_b[3];
    double M_ctrl_b[3];
} ControlCmd;

typedef struct {
    FlightPhase phase;
    double t_bo1;
    double t_stage;
    double t_bo2;
    double coast_duration_s;
    double s1_empty_mass_kg;
    double s2_full_mass_kg;
    double s2_empty_mass_kg;
    double delta_xcg_stage_m; /* CM forward shift along +x_b when dropping Stage 1 [m] */
} StagingController;

/* Initialize unguided Case 17 zero-delay staging controller. */
void staging_controller_init(StagingController *ctrl);

/* Return the ideal, zero-delay command vector for the current phase. */
ControlCmd staging_controller_cmd(const StagingController *ctrl);

/* Return the event residual g(t, m) whose zero triggers the next phase transition
 * (or 1.0 when no discrete transition remains in PHASE_ORBIT). */
double staging_controller_event_fn(const StagingController *ctrl, double t, double m);

/* Advance phase instantaneously at the exact event root, updating mass and applying
 * the physical CM position/velocity kinematic handoff at stage separation.
 * Returns 1 if a discrete transition occurred, 0 otherwise. */
int staging_controller_transition(StagingController *ctrl, double t, double y_state[14]);

#ifdef __cplusplus
}
#endif

#endif /* ROCKET_STAGING_CONTROLLER_H */
