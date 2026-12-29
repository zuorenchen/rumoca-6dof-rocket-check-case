"""Shared paths, WGS-84 geodesy constants/projections, timing, and JSON helpers for `rocketpy_bridge`."""

from __future__ import annotations

import importlib.metadata
import json
import math
import os
import platform
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
RESULTS_DIR = REPO_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

for _p in (REPO_ROOT, PYTHON_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ic_builder import (
    E2,
    F_WGS84,
    FT2M,
    OMEGA_E,
    R_SPHERE,
    RE_WGS84,
    dcm_to_quat,
    lla_to_ecef,
    ned_to_eci_dcm,
)

WGS84_B = RE_WGS84 * (1.0 - F_WGS84)
WGS84_EP2 = (RE_WGS84 * RE_WGS84 - WGS84_B * WGS84_B) / (WGS84_B * WGS84_B)

T = TypeVar("T")


def detect_cpu_model() -> str:
    """Return human-readable CPU model string on Linux or platform fallback."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("model name") and ":" in line:
                return line.split(":", 1)[1].strip()
    return platform.processor() or "CPU"


def runtime_env_metadata() -> dict[str, Any]:
    """Return common RocketPy version and CPU hardware metadata for JSON reports."""
    return {
        "rocketpy_version": importlib.metadata.version("rocketpy"),
        "cpu_count": int(max(1, os.cpu_count() or 1)),
        "cpu_model": detect_cpu_model(),
    }


def clean_json(val: object) -> object:
    """Recursively replace non-finite floats (`NaN`/`Inf`) with `None` for strict JSON output."""
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, dict):
        return {k: clean_json(v) for k, v in val.items()}
    if isinstance(val, list):
        return [clean_json(v) for v in val]
    return val


def write_json_report(json_path: Path, payload: dict[str, Any]) -> None:
    """Write a cleaned, strictly valid JSON report with trailing newline."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = clean_json(payload)
    json_path.write_text(json.dumps(cleaned, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def haversine_m(
    lat1_deg: np.ndarray | float,
    lon1_deg: np.ndarray | float,
    lat2_deg: np.ndarray | float,
    lon2_deg: np.ndarray | float,
) -> np.ndarray:
    """Great-circle horizontal distance [m] on mean spherical Earth `R_SPHERE`."""
    p1 = np.radians(lat1_deg)
    p2 = np.radians(lat2_deg)
    dp = p2 - p1
    dl = np.radians(np.asarray(lon2_deg) - np.asarray(lon1_deg))
    a = np.sin(0.5 * dp) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(0.5 * dl) ** 2
    return 2.0 * R_SPHERE * np.arcsin(np.minimum(1.0, np.sqrt(a)))


def lla_to_local_en_m(
    lats_deg: np.ndarray,
    lons_deg: np.ndarray,
    lat0_deg: float,
    lon0_deg: float,
    alt0_m: float,
    spherical_earth: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Project `(lat, lon)` arrays onto local `(East, North)` [m] tangent plane at `(lat0, lon0, alt0)`."""
    lat0 = math.radians(lat0_deg)
    lon0 = math.radians(lon0_deg)
    r_pad = lla_to_ecef(lat0, lon0, alt0_m, spherical_earth=spherical_earth)
    C_in0 = ned_to_eci_dcm(lat0, lon0)
    east = np.zeros(len(lats_deg), dtype=np.float64)
    north = np.zeros(len(lats_deg), dtype=np.float64)
    for i, (la, lo) in enumerate(zip(lats_deg, lons_deg, strict=False)):
        r_pt = lla_to_ecef(math.radians(float(la)), math.radians(float(lo)), alt0_m, spherical_earth=spherical_earth)
        ned = C_in0.T @ (r_pt - r_pad)
        north[i] = float(ned[0])
        east[i] = float(ned[1])
    return east, north


def median_timed_runs(
    fn: Callable[[], T],
    elapsed_ms_fn: Callable[[T], float],
    n_warmup: int = 1,
    n_timed: int = 2,
) -> tuple[T, float]:
    """Execute `n_warmup` untimed + `n_timed` timed runs and return `(last_result, median_ms)`."""
    result: T | None = None
    for _ in range(max(0, n_warmup)):
        result = fn()
    times_ms: list[float] = []
    for _ in range(max(1, n_timed)):
        result = fn()
        times_ms.append(float(elapsed_ms_fn(result)))
    assert result is not None
    return result, float(np.median(times_ms))


__all__ = [
    "E2",
    "FT2M",
    "F_WGS84",
    "OMEGA_E",
    "PLOTS_DIR",
    "PYTHON_DIR",
    "REPO_ROOT",
    "RESULTS_DIR",
    "RE_WGS84",
    "R_SPHERE",
    "WGS84_B",
    "WGS84_EP2",
    "clean_json",
    "dcm_to_quat",
    "detect_cpu_model",
    "haversine_m",
    "lla_to_ecef",
    "lla_to_local_en_m",
    "median_timed_runs",
    "ned_to_eci_dcm",
    "runtime_env_metadata",
    "write_json_report",
]
