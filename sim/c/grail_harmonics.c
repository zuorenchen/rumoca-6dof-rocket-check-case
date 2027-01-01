#include "grail_harmonics.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Fully normalized (4pi) Cartesian Cunningham recursion with precomputed
 * normalization factors (zero sqrt() calls inside the evaluation hot loop).
 * Numerically stable to degree/order 320+ with no polar singularity.
 */
struct GrailModel {
  int n_max;
  int n_tri;
  int stride;
  double r_ref_m;
  double mu_m3_s2;
  double *C;
  double *S;
  /* Precomputed recursion factors indexed by row-major (n * stride + m) */
  double *diag_fac; /* m = 1..n_max+1 */
  double *c1;       /* (n, m) for n >= m + 1 */
  double *c2;       /* (n, m) for n >= m + 2 */
  double *bp;       /* (n, m) */
  double *bm;       /* (n, m) */
  double *bz;       /* (n, m) */
  /* Scratch buffers */
  double *V;
  double *W;
};

static inline int tri_idx(int n, int m) {
  return (n * (n + 1)) / 2 + m;
}

GrailModel *grail_load_bin(const char *path) {
  FILE *fp = fopen(path, "rb");
  if (!fp) return NULL;
  char magic[8];
  if (fread(magic, 1, 8, fp) != 8 || memcmp(magic, "GRAIL320", 8) != 0) {
    fclose(fp);
    return NULL;
  }
  int32_t n_max = 0, pad = 0;
  double r_ref = 0.0, mu = 0.0;
  if (fread(&n_max, sizeof(int32_t), 1, fp) != 1 ||
      fread(&pad, sizeof(int32_t), 1, fp) != 1 ||
      fread(&r_ref, sizeof(double), 1, fp) != 1 ||
      fread(&mu, sizeof(double), 1, fp) != 1) {
    fclose(fp);
    return NULL;
  }
  if (n_max < 0 || n_max > 1200) {
    fclose(fp);
    return NULL;
  }
  int n_tri = ((n_max + 1) * (n_max + 2)) / 2;
  int stride = n_max + 2;
  size_t grid = (size_t)stride * (size_t)stride;

  GrailModel *gm = (GrailModel *)calloc(1, sizeof(GrailModel));
  if (!gm) { fclose(fp); return NULL; }
  gm->n_max = n_max;
  gm->n_tri = n_tri;
  gm->stride = stride;
  gm->r_ref_m = r_ref;
  gm->mu_m3_s2 = mu;
  gm->C = (double *)malloc((size_t)n_tri * sizeof(double));
  gm->S = (double *)malloc((size_t)n_tri * sizeof(double));
  gm->diag_fac = (double *)calloc((size_t)stride, sizeof(double));
  gm->c1 = (double *)calloc(grid, sizeof(double));
  gm->c2 = (double *)calloc(grid, sizeof(double));
  gm->bp = (double *)calloc(grid, sizeof(double));
  gm->bm = (double *)calloc(grid, sizeof(double));
  gm->bz = (double *)calloc(grid, sizeof(double));
  gm->V = (double *)calloc(grid, sizeof(double));
  gm->W = (double *)calloc(grid, sizeof(double));
  if (!gm->C || !gm->S || !gm->diag_fac || !gm->c1 || !gm->c2 ||
      !gm->bp || !gm->bm || !gm->bz || !gm->V || !gm->W ||
      fread(gm->C, sizeof(double), (size_t)n_tri, fp) != (size_t)n_tri ||
      fread(gm->S, sizeof(double), (size_t)n_tri, fp) != (size_t)n_tri) {
    fclose(fp);
    grail_free(gm);
    return NULL;
  }
  fclose(fp);

  /* Precompute all square-root normalization factors once at load time */
  for (int mm = 1; mm < stride; ++mm) {
    double dm = (double)mm;
    gm->diag_fac[mm] = (mm == 1) ? sqrt(3.0) : sqrt((2.0 * dm + 1.0) / (2.0 * dm));
  }
  for (int mm = 0; mm < n_max + 1; ++mm) {
    double dm = (double)mm;
    gm->c1[(mm + 1) * stride + mm] = sqrt(2.0 * (double)(mm + 1) + 1.0);
    for (int n = mm + 2; n < stride; ++n) {
      double dn = (double)n;
      double denom = (dn - dm) * (dn + dm);
      gm->c1[n * stride + mm] = sqrt(((2.0 * dn + 1.0) * (2.0 * dn - 1.0)) / denom);
      gm->c2[n * stride + mm] = sqrt(((2.0 * dn + 1.0) * (dn - dm - 1.0) * (dn + dm - 1.0)) /
                                     ((2.0 * dn - 3.0) * denom));
    }
  }
  for (int n = 0; n <= n_max; ++n) {
    double dn = (double)n;
    double nr = (2.0 * dn + 1.0) / (2.0 * dn + 3.0);
    gm->bp[n * stride + 0] = sqrt(0.5 * nr * (dn + 2.0) * (dn + 1.0));
    gm->bz[n * stride + 0] = sqrt(nr) * (dn + 1.0);
    for (int mm = 1; mm <= n; ++mm) {
      double dm = (double)mm;
      gm->bp[n * stride + mm] = 0.5 * sqrt(nr * (dn + dm + 2.0) * (dn + dm + 1.0));
      double bm_fac = (mm == 1) ? 2.0 : 1.0;
      gm->bm[n * stride + mm] = 0.5 * sqrt(bm_fac * nr * (dn - dm + 2.0) * (dn - dm + 1.0));
      gm->bz[n * stride + mm] = sqrt(nr * (dn - dm + 1.0) * (dn + dm + 1.0));
    }
  }
  return gm;
}

void grail_free(GrailModel *m) {
  if (!m) return;
  free(m->C);
  free(m->S);
  free(m->diag_fac);
  free(m->c1);
  free(m->c2);
  free(m->bp);
  free(m->bm);
  free(m->bz);
  free(m->V);
  free(m->W);
  free(m);
}

double grail_get_gm(const GrailModel *m) { return m ? m->mu_m3_s2 : 0.0; }
double grail_get_rref(const GrailModel *m) { return m ? m->r_ref_m : 0.0; }
int grail_get_nmax(const GrailModel *m) { return m ? m->n_max : 0; }

int grail_accel_pam(const GrailModel *m, int n_use, const double r_pam[3], double g_pam[3]) {
  if (!m || n_use < 0) return -1;
  if (n_use > m->n_max) n_use = m->n_max;

  const double x = r_pam[0];
  const double y = r_pam[1];
  const double z = r_pam[2];
  const double r2 = x * x + y * y + z * z;
  const double r = sqrt(r2);
  if (r <= 0.0) return -2;

  const double R = m->r_ref_m;
  const double d_r = R / r2;
  const double rho = R * d_r;
  const double xr = x * d_r;
  const double yr = y * d_r;
  const double zr = z * d_r;

  const int N = n_use + 1;
  const int st = m->stride;
  double *restrict V = m->V;
  double *restrict W = m->W;
  const double *restrict c1 = m->c1;
  const double *restrict c2 = m->c2;
  const double *restrict diag = m->diag_fac;

  V[0] = R / r;
  W[0] = 0.0;

  for (int mm = 1; mm <= N; ++mm) {
    const double fac = diag[mm];
    const double vp = V[(mm - 1) * st + (mm - 1)];
    const double wp = W[(mm - 1) * st + (mm - 1)];
    V[mm * st + mm] = fac * (xr * vp - yr * wp);
    W[mm * st + mm] = fac * (xr * wp + yr * vp);
  }

  for (int mm = 0; mm < N; ++mm) {
    {
      const int n = mm + 1;
      const double f1 = c1[n * st + mm] * zr;
      V[n * st + mm] = f1 * V[mm * st + mm];
      W[n * st + mm] = f1 * W[mm * st + mm];
    }
    for (int n = mm + 2; n <= N; ++n) {
      const int idx = n * st + mm;
      const double f1 = c1[idx] * zr;
      const double f2 = c2[idx] * rho;
      V[idx] = f1 * V[(n - 1) * st + mm] - f2 * V[(n - 2) * st + mm];
      W[idx] = f1 * W[(n - 1) * st + mm] - f2 * W[(n - 2) * st + mm];
    }
  }

  double ax = 0.0, ay = 0.0, az = 0.0;
  const double *restrict bp_tab = m->bp;
  const double *restrict bm_tab = m->bm;
  const double *restrict bz_tab = m->bz;
  const double *restrict C = m->C;
  const double *restrict S = m->S;

  for (int n = 0; n <= n_use; ++n) {
    const int n_base = n * (n + 1) / 2;
    const int r_n = n * st;
    const int r_n1 = (n + 1) * st;

    const double c0 = C[n_base];
    const double bp0 = bp_tab[r_n];
    ax -= bp0 * c0 * V[r_n1 + 1];
    ay -= bp0 * c0 * W[r_n1 + 1];
    az -= bz_tab[r_n] * c0 * V[r_n1];

    for (int mm = 1; mm <= n; ++mm) {
      const int idx = n_base + mm;
      const int rc = r_n + mm;
      const double cnm = C[idx];
      const double snm = S[idx];
      const double bp = bp_tab[rc];
      const double bm = bm_tab[rc];
      const double bz = bz_tab[rc];

      const double vp = V[r_n1 + mm + 1];
      const double wp = W[r_n1 + mm + 1];
      const double vm = V[r_n1 + mm - 1];
      const double wm = W[r_n1 + mm - 1];
      const double v0 = V[r_n1 + mm];
      const double w0 = W[r_n1 + mm];

      ax += -bp * (cnm * vp + snm * wp) + bm * (cnm * vm + snm * wm);
      ay += -bp * (cnm * wp - snm * vp) + bm * (-cnm * wm + snm * vm);
      az -= bz * (cnm * v0 + snm * w0);
    }
  }

  const double scale = m->mu_m3_s2 / (R * R);
  g_pam[0] = scale * ax;
  g_pam[1] = scale * ay;
  g_pam[2] = scale * az;
  return 0;
}
