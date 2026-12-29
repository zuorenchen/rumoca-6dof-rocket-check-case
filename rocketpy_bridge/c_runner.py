"""ctypes wrapper around Rumoca's pure-C99 DOPRI5 ascent & OpenMP Monte Carlo runner."""

from __future__ import annotations

import ctypes
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from c_plant_wrapper import CPlant

from .extractor import RocketPyExtractedParams

DEFAULT_RUNNER_SO = REPO_ROOT / "build" / "librocketpy_runner.so"


class RocketPyAscentConfigC(ctypes.Structure):
    """Exact C ABI mirror of `RocketPyAscentConfig` in `sim/rocketpy_c_runner.c`."""

    _fields_ = [
        ("lat_deg", ctypes.c_double),
        ("lon_deg", ctypes.c_double),
        ("elevation_m", ctypes.c_double),
        ("rail_length_m", ctypes.c_double),
        ("effective_1rl_m", ctypes.c_double),
        ("inclination_deg", ctypes.c_double),
        ("heading_deg", ctypes.c_double),
        ("rail_button_phi_rad", ctypes.c_double),
        ("burn_end_s", ctypes.c_double),
        ("max_time_s", ctypes.c_double),
        ("rtol", ctypes.c_double),
        ("atol", ctypes.c_double),
        ("max_step_s", ctypes.c_double),
        ("use_spherical_earth", ctypes.c_int),
        ("n_coast_knots", ctypes.c_int),
        ("coast_knots", ctypes.POINTER(ctypes.c_double)),
        ("has_air_brakes", ctypes.c_int),
        ("ab_override_rocket_drag", ctypes.c_int),
        ("ab_ref_area", ctypes.c_double),
        ("ab_n_sched", ctypes.c_int),
        ("ab_sched_t", ctypes.POINTER(ctypes.c_double)),
        ("ab_sched_u", ctypes.POINTER(ctypes.c_double)),
        ("ab_t_on", ctypes.c_double),
        ("ab_t_off", ctypes.c_double),
        ("ab_n_deploy", ctypes.c_int),
        ("ab_n_mach", ctypes.c_int),
        ("ab_deploy_grid", ctypes.POINTER(ctypes.c_double)),
        ("ab_mach_grid", ctypes.POINTER(ctypes.c_double)),
        ("ab_cd_table", ctypes.POINTER(ctypes.c_double)),
    ]


class RocketPyAscentSummaryC(ctypes.Structure):
    """Exact C ABI mirror of `RocketPyAscentSummary` in `sim/rocketpy_c_runner.c`."""

    _fields_ = [
        ("apogee_msl_m", ctypes.c_double),
        ("apogee_agl_m", ctypes.c_double),
        ("apogee_time_s", ctypes.c_double),
        ("apogee_lat_deg", ctypes.c_double),
        ("apogee_lon_deg", ctypes.c_double),
        ("apogee_east_m", ctypes.c_double),
        ("apogee_north_m", ctypes.c_double),
        ("out_of_rail_time_s", ctypes.c_double),
        ("out_of_rail_vel_m_s", ctypes.c_double),
        ("max_speed_m_s", ctypes.c_double),
        ("max_vz_m_s", ctypes.c_double),
        ("max_az_m_s2", ctypes.c_double),
        ("max_mach", ctypes.c_double),
        ("solve_wall_s", ctypes.c_double),
        ("n_rhs_evals", ctypes.c_int),
        ("reached_apogee", ctypes.c_int),
        ("status", ctypes.c_int),
    ]


@dataclass
class C99AscentResult:
    """Summary metrics and timing returned by `run_ascent_c99`."""

    apogee_msl_m: float
    apogee_agl_m: float
    apogee_time_s: float
    apogee_lat_deg: float
    apogee_lon_deg: float
    apogee_east_m: float
    apogee_north_m: float
    out_of_rail_time_s: float
    out_of_rail_vel_m_s: float
    max_speed_m_s: float
    max_vz_m_s: float
    max_az_m_s2: float
    max_mach: float
    solve_time_ms: float
    rtf: float
    n_rhs_evals: int
    reached_apogee: bool


@dataclass
class _ConfigBuffers:
    """Keep numpy backing arrays alive for the lifetime of a `RocketPyAscentConfigC`."""

    cfg: RocketPyAscentConfigC
    arrays: tuple[np.ndarray, ...]


def _dptr(arr: np.ndarray) -> ctypes.POINTER(ctypes.c_double):
    if arr.size == 0:
        return ctypes.POINTER(ctypes.c_double)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def extract_airbrakes_grid(
    air_brakes: Sequence[Any],
    schedule: Callable[[float], float] | None,
    coast_knots: Sequence[float] = (),
    max_time: float = 60.0,
) -> tuple[bool, int, float, np.ndarray, np.ndarray, float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Convert RocketPy AirBrakes drag curve + schedule into flat contiguous C arrays."""
    empty = np.empty(0, dtype=np.float64)
    if not air_brakes or schedule is None:
        return False, 0, 0.0, empty, empty, 0.0, 0.0, empty, empty, empty

    ab = air_brakes[0]
    cd_fn = ab.drag_coefficient
    src = getattr(cd_fn, "source", None)

    interp_method = cd_fn.get_interpolation_method() if hasattr(cd_fn, "get_interpolation_method") else None
    if (
        isinstance(src, np.ndarray)
        and src.ndim == 2
        and src.shape[1] >= 3
        and interp_method in ("linear", "bilinear")
    ):
        d_vals = np.unique(np.asarray(src[:, 0], dtype=np.float64))
        m_vals = np.unique(np.asarray(src[:, 1], dtype=np.float64))
        if d_vals.size * m_vals.size == src.shape[0]:
            grid = np.zeros((d_vals.size, m_vals.size), dtype=np.float64)
            d_idx = {float(v): i for i, v in enumerate(d_vals)}
            m_idx = {float(v): j for j, v in enumerate(m_vals)}
            for row in src:
                grid[d_idx[float(row[0])], m_idx[float(row[1])]] = float(row[2])
            deploy_grid = np.ascontiguousarray(d_vals, dtype=np.float64)
            mach_grid = np.ascontiguousarray(m_vals, dtype=np.float64)
            cd_table = np.ascontiguousarray(grid.ravel(), dtype=np.float64)
        else:
            d_min, d_max = float(np.min(d_vals)), float(np.max(d_vals))
            m_min, m_max = float(np.min(m_vals)), float(np.max(m_vals))
            deploy_grid = np.linspace(d_min, d_max, 41, dtype=np.float64)
            mach_grid = np.linspace(m_min, m_max, 41, dtype=np.float64)
            grid = np.zeros((41, 41), dtype=np.float64)
            for i, dv in enumerate(deploy_grid):
                for j, mv in enumerate(mach_grid):
                    grid[i, j] = float(cd_fn.get_value_opt(float(dv), float(mv))) if hasattr(cd_fn, "get_value_opt") else float(cd_fn(float(dv), float(mv)))
            cd_table = np.ascontiguousarray(grid.ravel(), dtype=np.float64)
    elif isinstance(src, np.ndarray) and src.ndim == 2 and src.shape[1] >= 3:
        # Dense 41x41 regular grid accurately captures RocketPy's Shepard 2D interpolation
        d_min, d_max = float(np.min(src[:, 0])), float(np.max(src[:, 0]))
        m_min, m_max = float(np.min(src[:, 1])), float(np.max(src[:, 1]))
        deploy_grid = np.linspace(d_min, d_max, 41, dtype=np.float64)
        mach_grid = np.linspace(m_min, m_max, 41, dtype=np.float64)
        grid = np.zeros((41, 41), dtype=np.float64)
        for i, dv in enumerate(deploy_grid):
            for j, mv in enumerate(mach_grid):
                grid[i, j] = float(cd_fn.get_value_opt(float(dv), float(mv))) if hasattr(cd_fn, "get_value_opt") else float(cd_fn(float(dv), float(mv)))
        cd_table = np.ascontiguousarray(grid.ravel(), dtype=np.float64)
    else:
        deploy_grid = np.linspace(0.0, 1.0, 41, dtype=np.float64)
        mach_grid = np.linspace(0.0, 1.5, 41, dtype=np.float64)
        grid = np.zeros((41, 41), dtype=np.float64)
        for i, dv in enumerate(deploy_grid):
            for j, mv in enumerate(mach_grid):
                grid[i, j] = float(cd_fn.get_value_opt(float(dv), float(mv))) if hasattr(cd_fn, "get_value_opt") else float(cd_fn(float(dv), float(mv)))
        cd_table = np.ascontiguousarray(grid.ravel(), dtype=np.float64)

    knots = sorted({float(tk) for tk in coast_knots})
    if len(knots) >= 2:
        t_on, t_off = knots[0], knots[-1]
    else:
        t_on, t_off = 0.0, float(max_time)

    # Dense 100 Hz schedule sampling across active window [t_on, t_off]
    n_sched = max(2, round((t_off - t_on) * 100.0) + 1)
    sched_t = np.linspace(t_on, t_off, n_sched, dtype=np.float64)
    # Guard right endpoint if schedule steps to 0 at t_off
    sched_u = np.array(
        [float(np.clip(schedule(float(ti)), 0.0, 1.0)) for ti in sched_t],
        dtype=np.float64,
    )
    if sched_u[-1] == 0.0 and n_sched >= 2:
        sched_u[-1] = sched_u[-2]

    return (
        True,
        int(bool(getattr(ab, "override_rocket_drag", False))),
        float(ab.reference_area),
        np.ascontiguousarray(sched_t, dtype=np.float64),
        np.ascontiguousarray(sched_u, dtype=np.float64),
        float(t_on),
        float(t_off),
        deploy_grid,
        mach_grid,
        cd_table,
    )


def _build_config_buffers(
    extracted: RocketPyExtractedParams,
    rail_length: float,
    inclination: float,
    heading: float,
    max_time: float,
    rtol: float,
    atol: float,
    max_step: float,
    use_spherical_earth: bool,
    air_brakes_schedule: Callable[[float], float] | None,
    coast_knots: Sequence[float],
) -> _ConfigBuffers:
    knots_arr = np.ascontiguousarray(sorted({float(tk) for tk in coast_knots}), dtype=np.float64)
    has_ab, ab_override, ab_area, sched_t, sched_u, t_on, t_off, d_grid, m_grid, cd_tab = extract_airbrakes_grid(
        extracted.air_brakes, air_brakes_schedule, coast_knots=coast_knots, max_time=max_time
    )
    cfg = RocketPyAscentConfigC(
        lat_deg=float(extracted.lat_deg),
        lon_deg=float(extracted.lon_deg),
        elevation_m=float(extracted.elevation_m),
        rail_length_m=float(rail_length),
        effective_1rl_m=float(extracted.effective_1rl_m),
        inclination_deg=float(inclination),
        heading_deg=float(heading),
        rail_button_phi_rad=float(extracted.rail_button_phi_rad),
        burn_end_s=float(extracted.burn_end_s),
        max_time_s=float(max_time),
        rtol=float(rtol),
        atol=float(atol),
        max_step_s=float(max_step),
        use_spherical_earth=1 if use_spherical_earth else 0,
        n_coast_knots=int(knots_arr.size),
        coast_knots=_dptr(knots_arr),
        has_air_brakes=1 if has_ab else 0,
        ab_override_rocket_drag=int(ab_override),
        ab_ref_area=float(ab_area),
        ab_n_sched=int(sched_t.size),
        ab_sched_t=_dptr(sched_t),
        ab_sched_u=_dptr(sched_u),
        ab_t_on=float(t_on),
        ab_t_off=float(t_off),
        ab_n_deploy=int(d_grid.size),
        ab_n_mach=int(m_grid.size),
        ab_deploy_grid=_dptr(d_grid),
        ab_mach_grid=_dptr(m_grid),
        ab_cd_table=_dptr(cd_tab),
    )
    return _ConfigBuffers(cfg=cfg, arrays=(knots_arr, sched_t, sched_u, d_grid, m_grid, cd_tab))


class RocketPyCRunner:
    """Thin ctypes handle around `build/librocketpy_runner.so`."""

    def __init__(self, so_path: Path | str = DEFAULT_RUNNER_SO) -> None:
        self.lib = ctypes.CDLL(str(so_path))
        self._p_len = self.lib.rocketpy_c_p_len
        self._p_len.argtypes = []
        self._p_len.restype = ctypes.c_int

        self._max_threads = self.lib.rocketpy_c_max_threads
        self._max_threads.argtypes = []
        self._max_threads.restype = ctypes.c_int

        self._run_ascent = self.lib.rocketpy_c_run_ascent
        self._run_ascent.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(RocketPyAscentConfigC),
            ctypes.POINTER(RocketPyAscentSummaryC),
        ]
        self._run_ascent.restype = ctypes.c_int

        self._run_mc = self.lib.rocketpy_c_run_monte_carlo
        self._run_mc.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(RocketPyAscentConfigC),
            ctypes.c_int,
            ctypes.POINTER(RocketPyAscentSummaryC),
        ]
        self._run_mc.restype = ctypes.c_double

        self.p_len = int(self._p_len())
        self.max_threads = int(self._max_threads())


def _summary_to_result(s: RocketPyAscentSummaryC, solve_time_s: float) -> C99AscentResult:
    rtf = (s.apogee_time_s / solve_time_s) if solve_time_s > 0.0 else math.inf
    return C99AscentResult(
        apogee_msl_m=float(s.apogee_msl_m),
        apogee_agl_m=float(s.apogee_agl_m),
        apogee_time_s=float(s.apogee_time_s),
        apogee_lat_deg=float(s.apogee_lat_deg),
        apogee_lon_deg=float(s.apogee_lon_deg),
        apogee_east_m=float(s.apogee_east_m),
        apogee_north_m=float(s.apogee_north_m),
        out_of_rail_time_s=float(s.out_of_rail_time_s),
        out_of_rail_vel_m_s=float(s.out_of_rail_vel_m_s),
        max_speed_m_s=float(s.max_speed_m_s),
        max_vz_m_s=float(s.max_vz_m_s),
        max_az_m_s2=float(s.max_az_m_s2),
        max_mach=float(s.max_mach),
        solve_time_ms=float(solve_time_s * 1000.0),
        rtf=float(rtf),
        n_rhs_evals=int(s.n_rhs_evals),
        reached_apogee=bool(s.reached_apogee),
    )


def run_ascent_c99(
    extracted: RocketPyExtractedParams,
    rail_length: float,
    inclination: float,
    heading: float,
    max_time: float = 60.0,
    rtol: float = 1.0e-6,
    atol: float = 1.0e-8,
    max_step: float = 0.25,
    use_spherical_earth: bool = False,
    air_brakes_schedule: Callable[[float], float] | None = None,
    coast_knots: Sequence[float] = (),
    p_vec: np.ndarray | None = None,
    n_warmup: int = 1,
    n_repeats: int = 5,
    runner: RocketPyCRunner | None = None,
    plant: CPlant | None = None,
) -> C99AscentResult:
    """Run an ascent-only 6-DoF simulation in pure C99 DOPRI5 and report median runtime."""
    rn = RocketPyCRunner() if runner is None else runner
    if p_vec is None:
        pl = CPlant.from_build("rocketpy") if plant is None else plant
        p_arr = np.ascontiguousarray(pl.make_params(extracted.params), dtype=np.float64)
    else:
        p_arr = np.ascontiguousarray(p_vec, dtype=np.float64)
    if p_arr.size != rn.p_len:
        raise ValueError(f"Expected p_vec length {rn.p_len}, got {p_arr.size}")

    buf = _build_config_buffers(
        extracted=extracted,
        rail_length=rail_length,
        inclination=inclination,
        heading=heading,
        max_time=max_time,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
        use_spherical_earth=use_spherical_earth,
        air_brakes_schedule=air_brakes_schedule,
        coast_knots=coast_knots,
    )
    summary = RocketPyAscentSummaryC()
    p_ptr = p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    for _ in range(max(0, n_warmup)):
        rc = rn._run_ascent(p_ptr, ctypes.byref(buf.cfg), ctypes.byref(summary))
        if rc != 0:
            raise RuntimeError(f"rocketpy_c_run_ascent warmup failed with status {rc}")

    times: list[float] = []
    for _ in range(max(1, n_repeats)):
        rc = rn._run_ascent(p_ptr, ctypes.byref(buf.cfg), ctypes.byref(summary))
        if rc != 0:
            raise RuntimeError(f"rocketpy_c_run_ascent failed with status {rc}")
        times.append(float(summary.solve_wall_s))
    return _summary_to_result(summary, float(np.median(times)))


def build_c99_config_from_extracted(
    extracted: RocketPyExtractedParams,
    rail_length: float,
    inclination: float,
    heading: float,
    max_time: float = 60.0,
    rtol: float = 1.0e-6,
    atol: float = 1.0e-8,
    max_step: float = 0.25,
    use_spherical_earth: bool = False,
    air_brakes_schedule: Callable[[float], float] | None = None,
    coast_knots: Sequence[float] = (),
) -> _ConfigBuffers:
    """Expose `_ConfigBuffers` builder for Monte Carlo batch preparation."""
    return _build_config_buffers(
        extracted=extracted,
        rail_length=rail_length,
        inclination=inclination,
        heading=heading,
        max_time=max_time,
        rtol=rtol,
        atol=atol,
        max_step=max_step,
        use_spherical_earth=use_spherical_earth,
        air_brakes_schedule=air_brakes_schedule,
        coast_knots=coast_knots,
    )


def run_monte_carlo_c99(
    p_batch: np.ndarray,
    config_buffers: Sequence[_ConfigBuffers],
    n_threads: int = 1,
    runner: RocketPyCRunner | None = None,
) -> tuple[float, list[C99AscentResult]]:
    """Run a batch of ascent-only 6-DoF flights in C99 (serial when `n_threads=1`, else OpenMP)."""
    rn = RocketPyCRunner() if runner is None else runner
    p_arr = np.ascontiguousarray(p_batch, dtype=np.float64)
    n_sims = int(p_arr.shape[0])
    if p_arr.ndim != 2 or p_arr.shape[1] != rn.p_len:
        raise ValueError(f"Expected p_batch shape (N, {rn.p_len}), got {p_arr.shape}")
    if len(config_buffers) != n_sims:
        raise ValueError(f"Expected {n_sims} config_buffers, got {len(config_buffers)}")

    cfg_arr = (RocketPyAscentConfigC * n_sims)()
    for i, cb in enumerate(config_buffers):
        cfg_arr[i] = cb.cfg
    sum_arr = (RocketPyAscentSummaryC * n_sims)()
    wall_s = float(
        rn._run_mc(
            n_sims,
            p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            cfg_arr,
            int(n_threads),
            sum_arr,
        )
    )
    results: list[C99AscentResult] = []
    for i in range(n_sims):
        s = sum_arr[i]
        if s.status != 0:
            raise RuntimeError(f"Monte Carlo C99 sim {i} failed with status {s.status}")
        results.append(_summary_to_result(s, float(s.solve_wall_s)))
    return wall_s, results
