#include "grail_harmonics.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Fully normalized (4pi) Cartesian Cunningham recursion (Montenbruck & Gill Eq. 3.28-3.33
 * with Holmes-Featherstone / Gottlieb normalization scaling).
 * Works cleanly for degree/order up to 320+ with zero overflow/underflow and no polar singularity.
 */
struct GrailModel {
  int n_max;
  int n_tri;
  double r_ref_m;
  double mu_m3_s2;
  double *C;
  double *S;
  /* Preallocated scratch arrays for Vbar, Wbar of size (n_max + 2) * (n_max + 2) */
  double *V;
  double *W;
  int stride;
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
  GrailModel *gm = (GrailModel *)calloc(1, sizeof(GrailModel));
  if (!gm) { fclose(fp); return NULL; }
  gm->n_max = n_max;
  gm->n_tri = n_tri;
  gm->r_ref_m = r_ref;
  gm->mu_m3_s2 = mu;
  gm->stride = stride;
  gm->C = (double *)malloc((size_t)n_tri * sizeof(double));
  gm->S = (double *)malloc((size_t)n_tri * sizeof(double));
  gm->V = (double *)calloc((size_t)stride * (size_t)stride, sizeof(double));
  gm->W = (double *)calloc((size_t)stride * (size_t)stride, sizeof(double));
  if (!gm->C || !gm->S || !gm->V || !gm->W ||
      fread(gm->C, sizeof(double), (size_t)n_tri, fp) != (size_t)n_tri ||
      fread(gm->S, sizeof(double), (size_t)n_tri, fp) != (size_t)n_tri) {
    fclose(fp);
    grail_free(gm);
    return NULL;
  }
  fclose(fp);
  return gm;
}

void grail_free(GrailModel *m) {
  if (!m) return;
  free(m->C);
  free(m->S);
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
  const double inv_r2 = 1.0 / r2;
  const double d_r = R * inv_r2;
  const double rho = R * d_r;
  const double xr = x * d_r;
  const double yr = y * d_r;
  const double zr = z * d_r;

  const int N = n_use + 1;
  const int st = m->stride;
  double *V = m->V;
  double *W = m->W;

  /* Vbar[0,0] = R / r, Wbar[0,0] = 0 */
  V[0] = R / r;
  W[0] = 0.0;

  /* Normalized sectorial diagonal:
   *   N(m,m) / N(m-1,m-1) = sqrt((2m+1) / (2m * delta))  (delta=1 for m=1, 2 for m>=2)
   *   Vbar(m,m) = sqrt((2m+1)/(2m) * (m==1 ? 2 : 1)) * (xr * Vbar(m-1,m-1) - yr * Wbar(m-1,m-1))
   */
  for (int mm = 1; mm <= N; ++mm) {
    const double dm = (double)mm;
    const double fac = (mm == 1) ? sqrt(3.0) : sqrt((2.0 * dm + 1.0) / (2.0 * dm));
    const double vp = V[(mm - 1) * st + (mm - 1)];
    const double wp = W[(mm - 1) * st + (mm - 1)];
    V[mm * st + mm] = fac * (xr * vp - yr * wp);
    W[mm * st + mm] = fac * (xr * wp + yr * vp);
  }

  /* Normalized sub-diagonal n = m + 1 and general tesseral/zonal recursion:
   *   Vbar(n,m) = sqrt((2n+1)(2n-1)/((n-m)(n+m))) * zr * Vbar(n-1,m)
   *             - sqrt((2n+1)(n-m-1)(n+m-1)/((2n-3)(n-m)(n+m))) * rho * Vbar(n-2,m)
   */
  for (int mm = 0; mm < N; ++mm) {
    const double dm = (double)mm;
    /* n = m + 1 */
    {
      const int n = mm + 1;
      const double fac1 = sqrt(2.0 * (double)n + 1.0);
      V[n * st + mm] = fac1 * zr * V[mm * st + mm];
      W[n * st + mm] = fac1 * zr * W[mm * st + mm];
    }
    for (int n = mm + 2; n <= N; ++n) {
      const double dn = (double)n;
      const double denom = (dn - dm) * (dn + dm);
      const double c1 = sqrt(((2.0 * dn + 1.0) * (2.0 * dn - 1.0)) / denom);
      const double c2 = sqrt(((2.0 * dn + 1.0) * (dn - dm - 1.0) * (dn + dm - 1.0)) /
                             ((2.0 * dn - 3.0) * denom));
      V[n * st + mm] = c1 * zr * V[(n - 1) * st + mm] - c2 * rho * V[(n - 2) * st + mm];
      W[n * st + mm] = c1 * zr * W[(n - 1) * st + mm] - c2 * rho * W[(n - 2) * st + mm];
    }
  }

  /* Sum normalized gradient (Montenbruck & Gill Eq. 3.33 normalized form):
   *   N_scale_z(n,m) = sqrt((2n+1)/(2n+3) * (n+1-m)*(n+1+m))
   *   N_scale_p(n,m) = sqrt((2n+1)/(2n+3) * (n+m+2)*(n+m+1) * (m==0 ? 2 : 1))
   *   N_scale_m(n,m) = sqrt((2n+1)/(2n+3) * (n-m+2)*(n-m+1) * (m==1 ? 0.5 : 1))  [for m>=1]
   *   Actually check standard identity using d/dr (V_nm) ratio directly:
   *     ax = sum_{n,m}:
   *       m=0: -b0 * Cbar(n,0) * Vbar(n+1,1)
   *       m>=1: 0.5 * ( -bp*(C*Vp + S*Wp) + bm*(C*Vm + S*Wm) )
   *   where:
   *     N(n,m) = sqrt((2-d_m0)(2n+1)(n-m)!/(n+m)!)
   *     V(n,m) = Vbar(n,m) / N(n,m)
   *     C(n,m) = Cbar(n,m) * N(n,m)
   *   => C(n,m)*V(n+1,m+1) = Cbar(n,m)*Vbar(n+1,m+1) * N(n,m)/N(n+1,m+1)
   *      C(n,m)*V(n+1,m-1) = Cbar(n,m)*Vbar(n+1,m-1) * N(n,m)/N(n+1,m-1) * (n-m+2)(n-m+1)
   *      C(n,m)*V(n+1,m)   = Cbar(n,m)*Vbar(n+1,m)   * N(n,m)/N(n+1,m)   * (n-m+1)
   */
  double ax = 0.0, ay = 0.0, az = 0.0;
  for (int n = 0; n <= n_use; ++n) {
    const double dn = (double)n;
    const double nr = (2.0 * dn + 1.0) / (2.0 * dn + 3.0);
    const int n1 = n + 1;

    /* m = 0 */
    {
      const double c0 = m->C[tri_idx(n, 0)];
      const double bp0 = sqrt(0.5 * nr * (dn + 2.0) * (dn + 1.0));
      const double bz0 = sqrt(nr) * (dn + 1.0);
      ax -= bp0 * c0 * V[n1 * st + 1];
      ay -= bp0 * c0 * W[n1 * st + 1];
      az -= bz0 * c0 * V[n1 * st + 0];
    }

    for (int mm = 1; mm <= n; ++mm) {
      const double dm = (double)mm;
      const int idx = tri_idx(n, mm);
      const double cnm = m->C[idx];
      const double snm = m->S[idx];
      const double bp = sqrt(nr * (dn + dm + 2.0) * (dn + dm + 1.0));
      const double bm_fac = (mm == 1) ? 2.0 : 1.0;
      const double bm = sqrt(bm_fac * nr * (dn - dm + 2.0) * (dn - dm + 1.0));
      const double bz = sqrt(nr * (dn - dm + 1.0) * (dn + dm + 1.0));

      const double vp = V[n1 * st + (mm + 1)];
      const double wp = W[n1 * st + (mm + 1)];
      const double vm = V[n1 * st + (mm - 1)];
      const double wm = W[n1 * st + (mm - 1)];
      const double v0 = V[n1 * st + mm];
      const double w0 = W[n1 * st + mm];

      ax += 0.5 * (-bp * (cnm * vp + snm * wp) + bm * (cnm * vm + snm * wm));
      ay += 0.5 * (-bp * (cnm * wp - snm * vp) + bm * (-cnm * wm + snm * vm));
      az -= bz * (cnm * v0 + snm * w0);
    }
  }

  const double scale = m->mu_m3_s2 / (R * R);
  g_pam[0] = scale * ax;
  g_pam[1] = scale * ay;
  g_pam[2] = scale * az;
  return 0;
}
