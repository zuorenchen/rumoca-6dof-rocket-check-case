#!/usr/bin/env python3
"""Compile RocketModel Modelica plants via Rumoca into C, CasADi, JAX, and Rust targets (in parallel)."""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import rumoca

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MODELICA_ROOT = REPO_ROOT
BUILD_DIR = REPO_ROOT / "build"
MANIFEST_PATH = BUILD_DIR / "plants_manifest.json"


@dataclass(frozen=True)
class PlantSpec:
    short: str
    qname: str
    n_states: int
    rel_mo: str | None = None
    inline_src: str | None = None

    @property
    def c_prefix(self) -> str:
        return self.qname.replace(".", "_")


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

# Single-source plant registry imported by plant_wrapper.py and test_codegen_and_ad.py.
PLANT_SPECS: tuple[PlantSpec, ...] = (
    PlantSpec("unified", "RocketModel.Plant.RigidBody6DOF", 14, rel_mo="RocketModel/Plant/RigidBody6DOF.mo"),
    PlantSpec("unified_atmos", "RocketModel.Plant.RigidBody6DOF_Atmos", 13, inline_src=UNIFIED_ATMOS_SRC),
    PlantSpec("unified_rocket", "RocketModel.Plant.RigidBody6DOF_Rocket", 14, inline_src=UNIFIED_ROCKET_SRC),
    PlantSpec("unified_orbital", "RocketModel.Plant.RigidBody6DOF_Orbital", 13, inline_src=UNIFIED_ORBITAL_SRC),
    PlantSpec("unified_hl20", "RocketModel.Plant.RigidBody6DOF_HL20", 13, inline_src=UNIFIED_HL20_SRC),
    PlantSpec("unified_lunar", "RocketModel.Plant.RigidBody6DOF_Lunar", 13, inline_src=UNIFIED_LUNAR_SRC),
    PlantSpec("rocket", "RocketModel.Plant.RocketPlant6DOF", 14, rel_mo="RocketModel/Plant/RocketPlant6DOF.mo"),
    PlantSpec("rocketpy", "RocketModel.Plant.RocketPyPlant6DOF", 13, rel_mo="RocketModel/Plant/RocketPyPlant6DOF.mo"),
    PlantSpec("autonomous_rocket", "RocketModel.Plant.RocketPlant6DOF_Autonomous", 25, inline_src=AUTONOMOUS_ROCKET_SRC),
    PlantSpec("two_stage_lv_rocket", "RocketModel.Plant.RocketPlant6DOF_TwoStageLV", 42, inline_src=TWO_STAGE_LV_ROCKET_SRC),
    PlantSpec("ins", "RocketModel.Navigation.StrapdownINS", 16, rel_mo="RocketModel/Navigation/StrapdownINS.mo"),
)

PLANT_SPECS_BY_SHORT: dict[str, PlantSpec] = {s.short: s for s in PLANT_SPECS}
PLANT_PREFIXES: dict[str, str] = {s.short: s.c_prefix for s in PLANT_SPECS}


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


def _compile_one_plant(spec: PlantSpec) -> tuple[str, dict[str, object], list[str]]:
    short_name = spec.qname.split(".")[-1]
    logs = [f"[rumoca] Compiling {spec.qname}"]
    # Fresh Session per model avoids duplicate top-level Constants.mo caching in Rumoca 0.11.1.
    sess = rumoca.Session(roots=[str(MODELICA_ROOT)])
    if spec.rel_mo is not None:
        model = sess.load(str(MODELICA_ROOT / spec.rel_mo), model=spec.qname)
    else:
        assert spec.inline_src is not None
        model = sess.loads(spec.inline_src, model=spec.qname)
    st = model.structure()
    logs.append(f"         structure: {st}")
    assert st.is_balanced and st.is_matched and st.n_algebraic_loops == 0

    c_dir = BUILD_DIR / f"c_{spec.short}"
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

    so_path = BUILD_DIR / f"lib{spec.short}_plant.so"
    cmd = ["gcc", "-O3", "-fPIC", "-shared", "-I", str(c_dir), *[str(p) for p in c_files], "-lm", "-o", str(so_path)]
    subprocess.run(cmd, check=True)
    logs.append(f"         built {so_path.relative_to(REPO_ROOT)}")

    assert c_hdr is not None and jax_path is not None
    dims = _parse_plant_dims(c_hdr, jax_path)
    entry: dict[str, object] = {
        "qname": spec.qname,
        "short": spec.short,
        **dims,
        "balanced": bool(st.is_balanced),
        "matched": bool(st.is_matched),
        "n_algebraic_loops": int(st.n_algebraic_loops),
        "targets": ["c-ode", "casadi-ode", "jax-ode", "rust-fixed-ode"],
    }
    return spec.short, entry, logs


def _load_manifest() -> dict[str, dict[str, object]]:
    if not MANIFEST_PATH.exists():
        return {}
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {entry["short"]: entry for entry in data.get("plants", []) if "short" in entry}


def _write_manifest(entries_by_short: dict[str, dict[str, object]]) -> None:
    ordered = [entries_by_short[s.short] for s in PLANT_SPECS if s.short in entries_by_short]
    payload = {
        "rumoca_version": importlib.metadata.version("rumoca"),
        "plants": ordered,
    }
    MANIFEST_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"         wrote {MANIFEST_PATH.relative_to(REPO_ROOT)}")


def build_all(only: set[str] | None = None, jobs: int | None = None) -> None:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    entries = _load_manifest()
    selected = [s for s in PLANT_SPECS if not only or s.short in only]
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
