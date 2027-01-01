#ifndef HL20_AERO_H
#define HL20_AERO_H

#ifdef __cplusplus
extern "C" {
#endif

/* Reference geometry from NASA TM-107580 & HL20_aero.dml */
#define HL20_CBAR_FT   28.240
#define HL20_BSPAN_FT  13.890
#define HL20_SWING_FT2 286.45
#define HL20_XMRC_FRAC 0.5400

/*
 * Input order (16):
 *   0: ALP_UNLIM [deg]    8: DBFUL [deg]
 *   1: BETA      [deg]    9: DBFUR [deg]
 *   2: XMACH     [-]     10: DBFLL [deg]
 *   3: PB        [rad/s] 11: DBFLR [deg]
 *   4: QB        [rad/s] 12: DWFL  [deg]
 *   5: RB        [rad/s] 13: DWFR  [deg]
 *   6: VRW       [ft/s]  14: DRUD  [deg]
 *   7: H_rwy     [ft]    15: DLG   [deg]
 *
 * Output order (6):
 *   0: CL   (lift, stability/wind axis)
 *   1: CD   (drag, stability/wind axis)
 *   2: CY   (side force, body axis)
 *   3: CR   (rolling moment about MRC, body axis)
 *   4: CM   (pitching moment about MRC, body axis)
 *   5: CN   (yawing moment about MRC, body axis)
 */
void hl20_aero_eval(const double in[16], double out[6]);

#ifdef __cplusplus
}
#endif

#endif /* HL20_AERO_H */
