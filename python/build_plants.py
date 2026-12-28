#!/usr/bin/env python3
"""Compile RocketSim Modelica plants via Rumoca into C, CasADi, JAX, and Rust targets."""

from __future__ import annotations

import subprocess
from pathlib import Path

import rumoca

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELICA_ROOT = REPO_ROOT / "modelica"
BUILD_DIR = REPO_ROOT / "build"

PLANTS = [
    ("RocketSim/Plant/RocketPlant6DOF.mo", "RocketSim.Plant.RocketPlant6DOF", "rocket"),
    ("RocketSim/Plant/PassiveSphere6DOF.mo", "RocketSim.Plant.PassiveSphere6DOF", "sphere"),
    ("RocketSim/Plant/PassiveBrick6DOF.mo", "RocketSim.Plant.PassiveBrick6DOF", "brick"),
    ("RocketSim/Plant/OrbitalSpacecraft6DOF.mo", "RocketSim.Plant.OrbitalSpacecraft6DOF", "orbital"),
    ("RocketSim/Plant/RocketPyPlant6DOF.mo", "RocketSim.Plant.RocketPyPlant6DOF", "rocketpy"),
]


def build_all(only: set[str] | None = None) -> None:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    for rel_mo, qname, short in PLANTS:
        if only and short not in only:
            continue
        mo_path = MODELICA_ROOT / rel_mo
        short_name = qname.split(".")[-1]
        print(f"[rumoca] Compiling {qname}")
        # Fresh Session per model avoids duplicate top-level Constants.mo caching in Rumoca 0.11.1.
        sess = rumoca.Session(roots=[str(MODELICA_ROOT)])
        model = sess.load(str(mo_path), model=qname)
        st = model.structure()
        print(f"         structure: {st}")
        assert st.is_balanced and st.is_matched and st.n_algebraic_loops == 0

        # Emit C, CasADi, and JAX targets
        c_dir = BUILD_DIR / f"c_{short}"
        c_dir.mkdir(parents=True, exist_ok=True)
        c_res = model.codegen("c-ode")
        c_files = []
        for f in c_res.files:
            out_path = c_dir / Path(f.path).name
            out_path.write_text(f.content)
            if out_path.suffix == ".c":
                c_files.append(out_path)
            print(f"         wrote {out_path.relative_to(REPO_ROOT)}")

        for tgt, subdir, suffix in [
            ("casadi-ode", "casadi", "_casadi.py"),
            ("jax-ode", "jax", "_jax.py"),
        ]:
            tdir = BUILD_DIR / subdir
            tdir.mkdir(parents=True, exist_ok=True)
            content = model.render(tgt)
            out_path = tdir / f"{short_name}{suffix}"
            out_path.write_text(content)
            print(f"         wrote {out_path.relative_to(REPO_ROOT)}")

        # Compile shared library with -O3 for ctypes/Julia C ABI
        so_path = BUILD_DIR / f"lib{short}_plant.so"
        cmd = ["gcc", "-O3", "-fPIC", "-shared", "-I", str(c_dir), *[str(p) for p in c_files], "-lm", "-o", str(so_path)]
        subprocess.run(cmd, check=True)
        print(f"         built {so_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", help="Optional subset of short plant names to compile")
    args = parser.parse_args()
    build_all(set(args.only) if args.only else None)
