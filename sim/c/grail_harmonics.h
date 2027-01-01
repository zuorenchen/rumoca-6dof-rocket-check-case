#ifndef GRAIL_HARMONICS_H
#define GRAIL_HARMONICS_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GrailModel GrailModel;

GrailModel *grail_load_bin(const char *path);
void grail_free(GrailModel *m);
double grail_get_gm(const GrailModel *m);
double grail_get_rref(const GrailModel *m);
int grail_get_nmax(const GrailModel *m);

/*
 * Evaluate normalized Cunningham spherical harmonic lunar gravitational acceleration
 * in the Moon Principal Axis (PAM) frame [m/s^2], truncated to degree/order n_use (<= n_max).
 * Numerically stable to degree/order 320+ (no factorials, zero polar singularity).
 */
int grail_accel_pam(const GrailModel *m, int n_use, const double r_pam[3], double g_pam[3]);

#ifdef __cplusplus
}
#endif

#endif /* GRAIL_HARMONICS_H */
