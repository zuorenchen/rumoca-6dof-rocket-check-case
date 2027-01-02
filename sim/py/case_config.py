"""Declarative per-case TOML configuration loader for the unified RigidBody6DOF plant."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from sim.py.ic_builder import build_eci_ic, build_orbital_ic

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CASES_DIR = REPO_ROOT / "params" / "cases"


@dataclass(frozen=True)
class PulseSpec:
    t_on_s: float
    t_off_s: float
    wrench: dict[str, float]


@dataclass(frozen=True)
class CaseConfig:
    case_id: str
    category: str
    description: str
    output_format: str
    t_end_s: float
    dt_out_s: float
    rtol: float
    atol: float
    ic: dict[str, Any]
    model_params: dict[str, Any]
    pulses: list[PulseSpec] = field(default_factory=list)
    simulation_extra: dict[str, Any] = field(default_factory=dict)
    meta_extra: dict[str, Any] = field(default_factory=dict)
    path: Path | None = None

    @property
    def has_initial_state(self) -> bool:
        return self.ic.get("mode") in {"geodetic", "orbital_lvlh", "inertial"}

    def build_initial_state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        mode = self.ic["mode"]
        if mode == "geodetic":
            return build_eci_ic(
                float(self.ic["lat_deg"]),
                float(self.ic["lon_deg"]),
                float(self.ic["alt_ft"]),
                tuple(float(v) for v in self.ic["v_ned_ft_s"]),  # type: ignore[arg-type]
                tuple(float(v) for v in self.ic["rpy_deg"]),  # type: ignore[arg-type]
                tuple(float(v) for v in self.ic["omega_b_wrt_ecef_deg_s"]),  # type: ignore[arg-type]
                spherical_earth=bool(self.ic.get("spherical_earth", False)),
                rotating_earth=bool(self.ic.get("rotating_earth", True)),
            )
        if mode == "orbital_lvlh":
            return build_orbital_ic(
                tuple(float(v) for v in self.ic["r_eci_m"]),  # type: ignore[arg-type]
                tuple(float(v) for v in self.ic["v_eci_mps"]),  # type: ignore[arg-type]
                tuple(float(v) for v in self.ic["lvlh_euler_deg"]),  # type: ignore[arg-type]
                rate_mode=str(self.ic.get("rate_mode", "zero_lvlh")),
                euler_order=str(self.ic.get("euler_order", "321")),
                extra_lvlh_rate_deg_s=tuple(float(v) for v in self.ic.get("extra_lvlh_rate_deg_s", (0.0, 0.0, 0.0))),  # type: ignore[arg-type]
            )
        if mode == "inertial":
            return (
                np.asarray(self.ic["r_eci_m"], dtype=np.float64),
                np.asarray(self.ic["v_eci_mps"], dtype=np.float64),
                np.asarray(self.ic["q_ib"], dtype=np.float64),
                np.asarray(self.ic["omega_b_rad_s"], dtype=np.float64),
            )
        raise ValueError(f"Unsupported initial_conditions.mode={mode!r} in {self.case_id}")


def load_case_config(path: Path) -> CaseConfig:
    """Load a single check-case TOML file into a structured CaseConfig."""
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    meta = data["meta"]
    sim = data["simulation"]
    pulses = [
        PulseSpec(
            t_on_s=float(p["t_on_s"]),
            t_off_s=float(p["t_off_s"]),
            wrench={k: float(v) for k, v in p["wrench"].items()},
        )
        for p in data.get("pulses", [])
    ]
    sim_extra = {k: v for k, v in sim.items() if k not in {"t_end_s", "dt_out_s", "rtol", "atol"}}
    meta_extra = {
        k: v for k, v in meta.items() if k not in {"case_id", "category", "description", "output_format"}
    }
    return CaseConfig(
        case_id=str(meta["case_id"]),
        category=str(meta["category"]),
        description=str(meta.get("description", "")),
        output_format=str(meta.get("output_format", meta["category"])),
        t_end_s=float(sim.get("t_end_s", 0.0)),
        dt_out_s=float(sim.get("dt_out_s", 0.0)),
        rtol=float(sim.get("rtol", 1e-12)),
        atol=float(sim.get("atol", 1e-12)),
        ic=dict(data.get("initial_conditions", {})),
        model_params=dict(data.get("model", {})),
        pulses=pulses,
        simulation_extra=sim_extra,
        meta_extra=meta_extra,
        path=path,
    )


def find_case_toml(case_id: str, cases_dir: Path = CASES_DIR) -> Path:
    """Locate `<category>/<case_id.lower()>.toml` under `params/cases/`."""
    fname = f"{case_id.lower()}.toml"
    matches = sorted(cases_dir.rglob(fname))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly 1 TOML for {case_id} ({fname}), found {len(matches)}: {matches}")
    return matches[0]


def load_all_case_configs(
    cases_dir: Path = CASES_DIR,
    categories: tuple[str, ...] = ("atmosphere", "orbital", "lunar", "reentry"),
) -> dict[str, CaseConfig]:
    """Load all check-case TOMLs under `params/cases/<category>/` keyed by `case_id`."""
    configs: dict[str, CaseConfig] = {}
    for cat in categories:
        cat_dir = cases_dir / cat
        if not cat_dir.exists():
            continue
        for p in sorted(cat_dir.glob("*.toml")):
            cfg = load_case_config(p)
            configs[cfg.case_id] = cfg
    return configs
