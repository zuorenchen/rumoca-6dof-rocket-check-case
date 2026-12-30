"""Deterministically emit CasADi C99 MEKF/UKF Jacobian kernels for libgnc_controller.so."""

from __future__ import annotations

from pathlib import Path

import casadi as ca

from controller.gnc.ins_backend import BUILD_DIR, RumocaINSBackend


def generate_ins_c_jac(build_dir: Path = BUILD_DIR) -> Path:
    """Write ``build/c_ins_jac/ins_mekf_jac.{c,h}`` from Rumoca StrapdownINS CasADi AD."""
    c_dir = Path(build_dir) / "c_ins_jac"
    c_path = c_dir / "ins_mekf_jac.c"
    backend = RumocaINSBackend(build_dir=build_dir, compile_c_jac=False)
    c_dir.mkdir(parents=True, exist_ok=True)
    gen = ca.CodeGenerator("ins_mekf_jac.c", {"with_header": True})
    gen.add(backend.phi_gamma_fn)
    gen.add(backend.h_jac_fn)
    gen.generate(str(c_dir) + "/")
    return c_path


if __name__ == "__main__":
    out = generate_ins_c_jac()
    print(f"Generated {out}")
