#!/usr/bin/env python3
"""Parse NASA PDS GRAIL SHADR file into LunarGravity8x8.mo and compact grail_320.bin."""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SHADR_PATH = REPO_ROOT / "reference" / "lunar" / "gggrx_1200a_head.tab"
MO_OUT = REPO_ROOT / "RocketModel" / "Environment" / "LunarGravity8x8.mo"
BIN_OUT = REPO_ROOT / "params" / "grail_320.bin"

N_MAX = 320


def parse_shadr(path: Path, n_max: int = N_MAX):
    with path.open("r", encoding="utf-8") as fh:
        hdr = [float(x) for x in re.split(r"[\s,]+", fh.readline().strip()) if x]
        r_ref_m = hdr[0] * 1000.0
        mu_m3_s2 = hdr[1] * 1e9
        norm_flag = int(round(hdr[5]))
        if norm_flag != 1:
            raise ValueError(f"Expected fully normalized SHADR (flag=1), got {norm_flag}")

        # Packed lower triangle index: n*(n+1)//2 + m
        size = (n_max + 1) * (n_max + 2) // 2
        C = np.zeros(size, dtype=np.float64)
        S = np.zeros(size, dtype=np.float64)
        C[0] = 1.0  # C_00 = 1.0

        for line in fh:
            parts = [tok for tok in re.split(r"[\s,]+", line.strip()) if tok]
            if len(parts) < 4:
                continue
            n = int(parts[0])
            m = int(parts[1])
            if n > n_max:
                break
            idx = n * (n + 1) // 2 + m
            C[idx] = float(parts[2])
            S[idx] = float(parts[3])
    return r_ref_m, mu_m3_s2, C, S


def _norm_factor(n: int, m: int) -> float:
    """Factor converting 4pi fully normalized (Cbar, Sbar) -> unnormalized (C, S)."""
    k = 1.0 if m == 0 else 2.0
    # sqrt(k * (2n+1) * (n-m)! / (n+m)!) using log-gamma to avoid overflow
    log_ratio = math.lgamma(n - m + 1) - math.lgamma(n + m + 1)
    return math.sqrt(k * (2 * n + 1) * math.exp(log_ratio))


def emit_bin(r_ref_m: float, mu_m3_s2: float, C: np.ndarray, S: np.ndarray, n_max: int) -> None:
    BIN_OUT.parent.mkdir(parents=True, exist_ok=True)
    # Header: magic (8B 'GRAIL320'), n_max (i32), pad (i32), r_ref_m (f64), mu_m3_s2 (f64)
    # Followed by interleaved C[idx], S[idx] float64? Keep C array then S array for cache friendliness.
    with BIN_OUT.open("wb") as fh:
        fh.write(b"GRAIL320")
        fh.write(struct.pack("<iidd", n_max, 0, r_ref_m, mu_m3_s2))
        fh.write(C.tobytes())
        fh.write(S.tobytes())
    print(f"[gen_grail] wrote {BIN_OUT.relative_to(REPO_ROOT)} ({BIN_OUT.stat().st_size} B, n_max={n_max})")


def emit_mo_8x8(r_ref_m: float, mu_m3_s2: float, C_bar: np.ndarray, S_bar: np.ndarray) -> None:
    C_un = np.zeros((9, 9), dtype=np.float64)
    S_un = np.zeros((9, 9), dtype=np.float64)
    for n in range(9):
        for m in range(n + 1):
            idx = n * (n + 1) // 2 + m
            nf = _norm_factor(n, m)
            C_un[n, m] = C_bar[idx] * nf
            S_un[n, m] = S_bar[idx] * nf

    def fmt_mat(M: np.ndarray) -> str:
        rows = []
        for i in range(9):
            rows.append("    " + ", ".join(f"{M[i, j]:.15e}" for j in range(9)))
        return ";\n".join(rows)

    src = f"""within RocketModel.Environment;
package LunarGravity8x8 "GRAIL gggrx_1200a 8x8 lunar spherical harmonic gravitation (Cunningham)"
  // Source: NASA PDS grail/grail-l-lgrs-5-rdr-v1/grail_1001/shadr/gggrx_1200a_sha.tab
  constant Real R_ref_m = {r_ref_m:.15e} "GRAIL reference radius [m]";
  constant Real mu_grail = {mu_m3_s2:.15e} "GRAIL gravitational parameter GM [m^3/s^2]";

  // Unnormalized GRAIL 8x8 coefficients (rows n=0..8, cols m=0..8)
  constant Real C_un[9, 9] = [
{fmt_mat(C_un)}
  ];

  constant Real S_un[9, 9] = [
{fmt_mat(S_un)}
  ];

  function accelPAM8x8 "GRAIL 8x8 gravitational acceleration in Moon Principal Axis (PAM) frame [m/s^2]"
    input Real r_pam[3];
    output Real g_pam[3];
  algorithm
    g_pam := RocketModel.Environment.GravityHarmonics.cunningham8x8(
      r_pam, R_ref_m, mu_grail, C_un, S_un);
  end accelPAM8x8;

  function accelMI "Rotate r_mi -> PAM, evaluate GRAIL (order 0=point mass, 8=8x8), rotate back to MI"
    input Real r_mi[3];
    input Real M_mi_to_pam[3, 3];
    input Real mu_central;
    input Real grav_order;
    output Real g_mi[3];
  protected
    Real r_pam[3];
    Real g_pam[3];
    Real r2;
    Real inv_r3;
    Real g_pm[3];
  algorithm
    r2 := r_mi[1] * r_mi[1] + r_mi[2] * r_mi[2] + r_mi[3] * r_mi[3];
    inv_r3 := -mu_central / (r2 * sqrt(r2));
    g_pm := {{inv_r3 * r_mi[1], inv_r3 * r_mi[2], inv_r3 * r_mi[3]}};
    if grav_order >= 0.5 then
      r_pam := M_mi_to_pam * r_mi;
      g_pam := accelPAM8x8(r_pam);
      g_mi := transpose(M_mi_to_pam) * g_pam;
    else
      g_mi := g_pm;
    end if;
  end accelMI;
end LunarGravity8x8;
"""
    MO_OUT.write_text(src, encoding="utf-8")
    print(f"[gen_grail] wrote {MO_OUT.relative_to(REPO_ROOT)} ({MO_OUT.stat().st_size} B)")


def main() -> None:
    r_ref_m, mu_m3_s2, C, S = parse_shadr(SHADR_PATH, N_MAX)
    print(f"[gen_grail] R_ref={r_ref_m:.3f} m, GM={mu_m3_s2:.6e} m^3/s^2, C20={C[3]:.12e}")
    emit_bin(r_ref_m, mu_m3_s2, C, S, N_MAX)
    emit_mo_8x8(r_ref_m, mu_m3_s2, C, S)


if __name__ == "__main__":
    main()
