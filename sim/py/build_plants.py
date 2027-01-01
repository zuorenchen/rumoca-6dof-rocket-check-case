#!/usr/bin/env python3
"""Compile RocketModel Modelica plants via Rumoca into C, CasADi, JAX, and Rust targets (in parallel)."""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import rumoca

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MODELICA_ROOT = REPO_ROOT
BUILD_DIR = REPO_ROOT / "build"
MANIFEST_PATH = BUILD_DIR / "plants_manifest.json"

UNIFIED_ATMOS_SRC = """
within RocketModel.Plant;
model RigidBody6DOF_Atmos = RigidBody6DOF(
  enable_earth_atmos = true,
  enable_earth_orbital = false,
  enable_propulsion = false) "13-state lean hybrid RigidBody6DOF build for passive atmospheric cases";
"""

UNIFIED_ROCKET_SRC = """
within RocketModel.Plant;
model RigidBody6DOF_Rocket = RigidBody6DOF(
  enable_earth_atmos = true,
  enable_earth_orbital = false,
  enable_propulsion = true) "14-state lean hybrid RigidBody6DOF build for staged rocket Case 17";
"""

UNIFIED_ORBITAL_SRC = """
within RocketModel.Plant;
model RigidBody6DOF_Orbital = RigidBody6DOF(
  enable_earth_atmos = false,
  enable_earth_orbital = true,
  enable_propulsion = false) "13-state lean hybrid RigidBody6DOF build for orbital check-cases";
"""

UNIFIED_HL20_SRC = """
within RocketModel.Plant;
model RigidBody6DOF_HL20 = RigidBody6DOF(
  enable_earth_atmos = true,
  enable_earth_orbital = false,
  enable_propulsion = false,
  enable_hl20_aero = true) "13-state lean hybrid RigidBody6DOF build for NASA HL-20 reentry check-cases";
"""

UNIFIED_LUNAR_SRC = """
within RocketModel.Plant;
model RigidBody6DOF_Lunar = RigidBody6DOF(
  enable_earth_atmos = false,
  enable_earth_orbital = false,
  enable_propulsion = false,
  enable_lunar_env = true) "13-state lean hybrid RigidBody6DOF build for NASA NESC 2023 Lunar check-cases";
"""

AUTONOMOUS_ROCKET_SRC = """
within RocketModel.Plant;
model RocketPlant6DOF_Autonomous = RocketPlant6DOF(
  enable_tvc = true,
  enable_imu = true,
  enable_gps = true) "25-state RocketPlant6DOF build with TVC, LN-200S IMU, and TR-2S GPS";
"""

TWO_STAGE_LV_ROCKET_SRC = """
within RocketModel.Plant;
model RocketPlant6DOF_TwoStageLV = RocketPlant6DOF(
  redeclare package Vehicle = RocketModel.Generated.VehicleTwoStageLV,
  enable_tvc = true,
  enable_throttle = true,
  enable_imu = true,
  enable_gps = true,
  enable_slosh = true,
  enable_flex = true) "42-state TwoStageLV-class LOX/RP-1 build with TVC, throttle, IMU, GPS, slosh, and flex";
"""

PLANTS: list[tuple[str | None, str, str]] = [
    ("RocketModel/Plant/RigidBody6DOF.mo", "RocketModel.Plant.RigidBody6DOF", "unified"),
    (None, "RocketModel.Plant.RigidBody6DOF_Atmos", "unified_atmos"),
    (None, "RocketModel.Plant.RigidBody6DOF_Rocket", "unified_rocket"),
    (None, "RocketModel.Plant.RigidBody6DOF_Orbital", "unified_orbital"),
    (None, "RocketModel.Plant.RigidBody6DOF_HL20", "unified_hl20"),
    (None, "RocketModel.Plant.RigidBody6DOF_Lunar", "unified_lunar"),
    ("RocketModel/Plant/RocketPlant6DOF.mo", "RocketModel.Plant.RocketPlant6DOF", "rocket"),
    ("RocketModel/Plant/PassiveSphere6DOF.mo", "RocketModel.Plant.PassiveSphere6DOF", "sphere"),
    ("RocketModel/Plant/PassiveBrick6DOF.mo", "RocketModel.Plant.PassiveBrick6DOF", "brick"),
    ("RocketModel/Plant/OrbitalSpacecraft6DOF.mo", "RocketModel.Plant.OrbitalSpacecraft6DOF", "orbital"),
    ("RocketModel/Plant/RocketPyPlant6DOF.mo", "RocketModel.Plant.RocketPyPlant6DOF", "rocketpy"),
    (None, "RocketModel.Plant.RocketPlant6DOF_Autonomous", "autonomous_rocket"),
    (None, "RocketModel.Plant.RocketPlant6DOF_TwoStageLV", "two_stage_lv_rocket"),
    ("RocketModel/Navigation/StrapdownINS.mo", "RocketModel.Navigation.StrapdownINS", "ins"),
]

INLINE_SOURCES: dict[str, str] = {
    "unified_atmos": UNIFIED_ATMOS_SRC,
    "unified_rocket": UNIFIED_ROCKET_SRC,
    "unified_orbital": UNIFIED_ORBITAL_SRC,
    "unified_hl20": UNIFIED_HL20_SRC,
    "unified_lunar": UNIFIED_LUNAR_SRC,
    "autonomous_rocket": AUTONOMOUS_ROCKET_SRC,
    "two_stage_lv_rocket": TWO_STAGE_LV_ROCKET_SRC,
}


def _parse_plant_dims(c_hdr: Path, jax_path: Path) -> dict[str, int]:
    hdr_text = c_hdr.read_text(encoding="utf-8")
    m_y = re.search(r"Y_LEN\s*=\s*(\d+)", hdr_text)
    m_p = re.search(r"P_LEN\s*=\s*(\d+)", hdr_text)
    m_d = re.search(r"DERIVATIVE_LEN\s*=\s*(\d+)", hdr_text)
    jax_text = jax_path.read_text(encoding="utf-8")
    m_u = re.search(r"^N_U\s*=\s*(\d+)", jax_text, re.MULTILINE)
    m_np = re.search(r"^N_P\s*=\s*(\d+)", jax_text, re.MULTILINE)
    if not (m_y and m_p and m_d and m_u and m_np):
        raise ValueError(f"Could not parse dimensions from {c_hdr} / {jax_path}")
    return {
        "n_states": int(m_d.group(1)),
        "n_inputs": int(m_u.group(1)),
        "n_params": int(m_np.group(1)),
        "y_len": int(m_y.group(1)),
        "p_len": int(m_p.group(1)),
    }


def _compile_one_plant(spec: tuple[str | None, str, str]) -> tuple[str, dict[str, object], list[str]]:
    rel_mo, qname, short = spec
    short_name = qname.split(".")[-1]
    logs = [f"[rumoca] Compiling {qname}"]
    # Fresh Session per model avoids duplicate top-level Constants.mo caching in Rumoca 0.11.1.
    sess = rumoca.Session(roots=[str(MODELICA_ROOT)])
    if rel_mo is not None:
        model = sess.load(str(MODELICA_ROOT / rel_mo), model=qname)
    else:
        model = sess.loads(INLINE_SOURCES[short], model=qname)
    st = model.structure()
    logs.append(f"         structure: {st}")
    assert st.is_balanced and st.is_matched and st.n_algebraic_loops == 0

    c_dir = BUILD_DIR / f"c_{short}"
    c_dir.mkdir(parents=True, exist_ok=True)
    c_res = model.codegen("c-ode")
    c_files = []
    c_hdr: Path | None = None
    for f in c_res.files:
        out_path = c_dir / Path(f.path).name
        out_path.write_text(f.content)
        if out_path.suffix == ".c":
            c_files.append(out_path)
        elif out_path.suffix == ".h":
            c_hdr = out_path
        logs.append(f"         wrote {out_path.relative_to(REPO_ROOT)}")

    jax_path: Path | None = None
    for tgt, subdir, suffix in [
        ("casadi-ode", "casadi", "_casadi.py"),
        ("jax-ode", "jax", "_jax.py"),
    ]:
        tdir = BUILD_DIR / subdir
        tdir.mkdir(parents=True, exist_ok=True)
        content = model.render(tgt)
        out_path = tdir / f"{short_name}{suffix}"
        out_path.write_text(content)
        if tgt == "jax-ode":
            jax_path = out_path
        logs.append(f"         wrote {out_path.relative_to(REPO_ROOT)}")

    so_path = BUILD_DIR / f"lib{short}_plant.so"
    cmd = ["gcc", "-O3", "-fPIC", "-shared", "-I", str(c_dir), *[str(p) for p in c_files], "-lm", "-o", str(so_path)]
    subprocess.run(cmd, check=True)
    logs.append(f"         built {so_path.relative_to(REPO_ROOT)}")

    assert c_hdr is not None and jax_path is not None
    dims = _parse_plant_dims(c_hdr, jax_path)
    entry: dict[str, object] = {
        "qname": qname,
        "short": short,
        **dims,
        "balanced": bool(st.is_balanced),
        "matched": bool(st.is_matched),
        "n_algebraic_loops": int(st.n_algebraic_loops),
        "targets": ["c-ode", "casadi-ode", "jax-ode", "rust-fixed-ode"],
    }
    return short, entry, logs


def _load_manifest() -> dict[str, dict[str, object]]:
    if not MANIFEST_PATH.exists():
        return {}
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {entry["short"]: entry for entry in data.get("plants", []) if "short" in entry}


def _write_manifest(entries_by_short: dict[str, dict[str, object]]) -> None:
    ordered = [entries_by_short[short] for _, _, short in PLANTS if short in entries_by_short]
    payload = {
        "rumoca_version": importlib.metadata.version("rumoca"),
        "plants": ordered,
    }
    MANIFEST_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"         wrote {MANIFEST_PATH.relative_to(REPO_ROOT)}")


def _build_aux_c_libs() -> None:
    hl20_c = REPO_ROOT / "sim" / "c" / "hl20_aero.c"
    if hl20_c.exists():
        out_so = BUILD_DIR / "libhl20_aero.so"
        subprocess.run(
            ["gcc", "-O3", "-fPIC", "-shared", "-Wall", "-Wextra", str(hl20_c), "-lm", "-o", str(out_so)],
            check=True,
        )
        print(f"         built {out_so.relative_to(REPO_ROOT)}")
    grail_c = REPO_ROOT / "sim" / "c" / "grail_harmonics.c"
    if grail_c.exists():
        out_so = BUILD_DIR / "libgrail.so"
        subprocess.run(
            ["gcc", "-O3", "-fPIC", "-shared", "-Wall", "-Wextra", str(grail_c), "-lm", "-o", str(out_so)],
            check=True,
        )
        print(f"         built {out_so.relative_to(REPO_ROOT)}")


def build_all(only: set[str] | None = None, jobs: int | None = None) -> None:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    if not only or "unified_hl20" in only or "hl20_aero" in only or "unified_lunar" in only or "grail" in only:
        _build_aux_c_libs()
    entries = _load_manifest()
    selected = [spec for spec in PLANTS if not only or spec[2] in only]
    if not selected:
        return
    n_workers = max(1, min(len(selected), jobs if jobs is not None else (os.cpu_count() or 1)))
    if n_workers == 1:
        for spec in selected:
            short, entry, logs = _compile_one_plant(spec)
            for line in logs:
                print(line)
            entries[short] = entry
    else:
        print(f"[rumoca] Compiling {len(selected)} plants in parallel (jobs={n_workers})")
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futures = [ex.submit(_compile_one_plant, spec) for spec in selected]
            for fut in as_completed(futures):
                short, entry, logs = fut.result()
                for line in logs:
                    print(line)
                entries[short] = entry
    _write_manifest(entries)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", help="Optional subset of short plant names to compile")
    parser.add_argument("--jobs", "-j", type=int, default=None, help="Parallel compile workers (default: cpu_count)")
    args = parser.parse_args()
    build_all(set(args.only) if args.only else None, jobs=args.jobs)
