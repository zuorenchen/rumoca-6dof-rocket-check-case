#!/usr/bin/env python3
"""Benchmark CPU-only ascent Monte Carlo runtimes: RocketPy vs Rumoca C99 (serial & OpenMP)."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import platform
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rocketpy import MonteCarlo
from rocketpy.simulation.monte_carlo import _seed_sequence_to_int

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from c_plant_wrapper import CPlant

from rocketpy_bridge.c_runner import (
    RocketPyCRunner,
    build_c99_config_from_extracted,
    run_monte_carlo_c99,
)
from rocketpy_bridge.examples import build_calisto_monte_carlo
from rocketpy_bridge.extractor import extract_rocketpy_params

METRICS_JSON_PATH = REPO_ROOT / "results" / "rocketpy_mc_metrics.json"
PLOT_PATH = REPO_ROOT / "results" / "plots" / "rocketpy_mc_benchmark.png"
ROCKETPY_METRICS_PATH = REPO_ROOT / "results" / "rocketpy_metrics.json"


def _detect_cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("model name") and ":" in line:
                return line.split(":", 1)[1].strip()
    return platform.processor() or "CPU"


def _clean_json(val: object) -> object:
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, dict):
        return {k: _clean_json(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_clean_json(v) for v in val]
    return val


def _sample_rocketpy_stochastic(bundle: Any, n_sims: int, seed: int, plant: CPlant) -> tuple[float, np.ndarray, list[Any]]:
    """Draw N samples via RocketPy's unmodified `Stochastic*` classes matching `MonteCarlo` seeding."""
    p_batch = np.zeros((n_sims, plant.p_len), dtype=np.float64)
    cfg_bufs = []
    t0 = time.perf_counter()
    for i in range(n_sims):
        # Match RocketPy MonteCarlo.__seed_this_simulation bit-for-bit across env, rocket, and flight
        child = np.random.SeedSequence([seed, i])
        env_s, rkt_s, flt_s = child.spawn(3)
        bundle.stochastic_env._set_stochastic(_seed_sequence_to_int(env_s))
        bundle.stochastic_rocket._set_stochastic(_seed_sequence_to_int(rkt_s))
        bundle.stochastic_flight._set_stochastic(_seed_sequence_to_int(flt_s))
        env_i = bundle.stochastic_env.create_object()
        r_i = bundle.stochastic_rocket.create_object()
        flt_cfg = next(bundle.stochastic_flight.dict_generator())
        inc_i = float(flt_cfg.get("inclination", bundle.inclination_mean))
        hdg_i = float(flt_cfg.get("heading", bundle.heading_mean))
        ext_i = extract_rocketpy_params(r_i, env_i, rail_length=bundle.rail_length)
        p_batch[i] = plant.make_params(ext_i.params)
        cfg_bufs.append(
            build_c99_config_from_extracted(
                ext_i,
                rail_length=bundle.rail_length,
                inclination=inc_i,
                heading=hdg_i,
                max_time=60.0,
            )
        )
    return time.perf_counter() - t0, p_batch, cfg_bufs


def _sample_parametric_calisto(
    bundle: Any,
    n_sims: int,
    seed: int,
    plant: CPlant,
) -> tuple[float, np.ndarray, list[Any]]:
    """Vectorized NumPy dispersion draw directly over Calisto's extracted C99 parameter array."""
    t0 = time.perf_counter()
    ext_nom = extract_rocketpy_params(bundle.rocket, bundle.environment, rail_length=bundle.rail_length)
    p_base = plant.make_params(ext_nom.params)

    # Resolve parameter slice indices once
    s_mass = plant.p_slot("mot_mass_tab")
    s_mdot = plant.p_slot("mot_mdot_tab")
    s_thrust = plant.p_slot("mot_thrust_tab")
    s_Iyy = plant.p_slot("mot_Iyy_cm_tab")
    s_Izz = plant.p_slot("mot_Izz_cm_tab")
    s_Sref = plant.p_slot("S_ref")
    s_we = plant.p_slot("env_we_tab")
    s_wn = plant.p_slot("env_wn_tab")

    nom_impulse = float(bundle.motor.total_impulse)
    nom_dry_mass = float(bundle.rocket.mass)
    nom_prop_mass = float(bundle.motor.propellant_initial_mass)
    nom_radius = float(bundle.rocket.radius)

    rng = np.random.default_rng(seed)
    p_batch = np.broadcast_to(p_base, (n_sims, plant.p_len)).copy()

    # Match RocketPy notebook stochastic distributions
    mass_draws = rng.normal(15.426, 0.5, size=n_sims)
    dm_rocket = mass_draws - nom_dry_mass
    rho_grain_draws = np.maximum(500.0, rng.normal(1815.0, 50.0, size=n_sims))
    rho_scale = rho_grain_draws / 1815.0
    dm_prop = nom_prop_mass * (rho_scale - 1.0)
    prop_frac = np.linspace(1.0, 0.0, 64, dtype=np.float64)[None, :]
    p_batch[:, s_mass : s_mass + 64] += dm_rocket[:, None] + dm_prop[:, None] * prop_frac

    impulse_draws = np.maximum(1000.0, rng.normal(6500.0, 1000.0, size=n_sims))
    imp_scale = impulse_draws / nom_impulse
    p_batch[:, s_thrust : s_thrust + 128] *= imp_scale[:, None]
    p_batch[:, s_mdot : s_mdot + 128] *= rho_scale[:, None]

    # Inertia perturbation about nominal CM
    dI22 = rng.normal(0.0, 0.01, size=n_sims)
    dI33 = rng.normal(0.0, 0.01, size=n_sims)
    p_batch[:, s_Iyy : s_Iyy + 64] = np.maximum(0.05, p_batch[:, s_Iyy : s_Iyy + 64] + dI22[:, None])
    p_batch[:, s_Izz : s_Izz + 64] = np.maximum(0.05, p_batch[:, s_Izz : s_Izz + 64] + dI33[:, None])

    # Rocket radius perturbation -> cross-sectional reference area S_ref
    dr = rng.normal(0.0, 0.0127 / 2000.0, size=n_sims)
    r_draws = np.maximum(0.01, nom_radius + dr)
    p_batch[:, s_Sref] = math.pi * r_draws * r_draws

    # Wind velocity scale factors
    wx_scale = rng.normal(1.0, 0.15, size=n_sims)
    wy_scale = rng.normal(1.0, 0.15, size=n_sims)
    p_batch[:, s_we : s_we + 64] *= wx_scale[:, None]
    p_batch[:, s_wn : s_wn + 64] *= wy_scale[:, None]

    inc_draws = rng.normal(bundle.inclination_mean, bundle.inclination_std, size=n_sims)
    hdg_draws = rng.normal(bundle.heading_mean, bundle.heading_std, size=n_sims)

    cfg_bufs = [
        build_c99_config_from_extracted(
            ext_nom,
            rail_length=bundle.rail_length,
            inclination=float(inc_draws[i]),
            heading=float(hdg_draws[i]),
            max_time=60.0,
        )
        for i in range(n_sims)
    ]
    return time.perf_counter() - t0, p_batch, cfg_bufs


def _make_benchmark_plot(
    plot_path: Path,
    cpu_count: int,
    modes: dict[str, dict[str, Any]],
    rp_apogees: np.ndarray,
    rp_east: np.ndarray,
    rp_north: np.ndarray,
    rum_apogees: np.ndarray,
    rum_east: np.ndarray,
    rum_north: np.ndarray,
    single_flights_path: Path | None,
) -> None:
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), constrained_layout=True)
    fig.suptitle(f"RocketPy vs Rumoca Ascent-Only CPU Benchmark ({cpu_count} CPU Cores)", fontsize=13, fontweight="bold")

    # Panel 1: Log-scale per-flight runtime [ms/sim] across 4 real flights + Calisto MC
    ax = axes[0]
    labels: list[str] = []
    vals: list[float] = []
    colors: list[str] = []

    if single_flights_path is not None and single_flights_path.exists():
        sf_data = json.loads(single_flights_path.read_text(encoding="utf-8"))
        for f in sf_data.get("flights", []):
            short = f["key"].replace("bella_lui", "Bella").replace("ndrt_2020", "NDRT").replace("cavour", "Cavour").replace("camoes", "Camões")
            if f.get("rp_solve_time_ms") is not None:
                labels.append(f"{short}\n(RP)")
                vals.append(float(f["rp_solve_time_ms"]))
                colors.append("#d62728")
            if f.get("c99_solve_time_ms") is not None:
                labels.append(f"{short}\n(C99)")
                vals.append(float(f["c99_solve_time_ms"]))
                colors.append("#1f77b4")

    mc_bars = [
        ("rp_serial", "Calisto MC\nRP (1c)", "#d62728"),
        ("rp_parallel", f"Calisto MC\nRP ({cpu_count}c)", "#ff9896"),
        ("rumoca_param_1core", "Calisto MC\nC99 (1c)", "#1f77b4"),
        ("rumoca_param_omp", f"Calisto MC\nC99 ({cpu_count}c)", "#2ca02c"),
    ]
    for mkey, lbl, col in mc_bars:
        if mkey in modes and modes[mkey].get("ms_per_sim") is not None:
            labels.append(lbl)
            vals.append(float(modes[mkey]["ms_per_sim"]))
            colors.append(col)

    x = np.arange(len(vals))
    bars = ax.bar(x, vals, color=colors, edgecolor="#333333", linewidth=0.5)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.0, rotation=35, ha="right")
    ax.set_ylabel("Ascent Runtime [ms / flight] (log scale)")
    ax.set_title("Per-Flight Ascent CPU Runtime", fontsize=11, fontweight="bold")
    ax.grid(True, axis="y", which="both", alpha=0.3)
    if vals:
        ax.set_ylim(min(vals) * 0.4, max(vals) * 3.5)
    for b, v in zip(bars, vals, strict=False):
        txt = f"{v:.1f}" if v < 10.0 else f"{v:.0f}"
        ax.text(b.get_x() + b.get_width() * 0.5, v * 1.15, txt, ha="center", va="bottom", fontsize=6.8)

    # Panel 2: Apogee AGL distribution histogram
    ax = axes[1]
    ax.hist(rum_apogees, bins=30, density=True, alpha=0.65, color="#1f77b4", edgecolor="white", label=f"Rumoca C99 (N={len(rum_apogees)})")
    ax.hist(rp_apogees, bins=12, density=True, alpha=0.55, color="#d62728", edgecolor="white", label=f"RocketPy (N={len(rp_apogees)})")
    ax.set_xlabel("Apogee AGL [m]")
    ax.set_ylabel("Probability Density [1/m]")
    ax.set_title("Calisto MC Apogee Distribution", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    ax.text(
        0.03,
        0.96,
        f"Rumoca: {np.mean(rum_apogees):.0f} ± {np.std(rum_apogees):.0f} m\n"
        f"RocketPy: {np.mean(rp_apogees):.0f} ± {np.std(rp_apogees):.0f} m",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88, "edgecolor": "#cccccc"},
    )

    # Panel 3: Horizontal apogee dispersion (East vs North from pad)
    ax = axes[2]
    ax.scatter(rum_east, rum_north, s=10, alpha=0.45, color="#1f77b4", label=f"Rumoca C99 (N={len(rum_east)})")
    ax.scatter(rp_east, rp_north, s=28, alpha=0.9, color="#d62728", marker="x", lw=1.2, label=f"RocketPy (N={len(rp_east)})")
    ax.scatter([0.0], [0.0], color="black", marker="^", s=55, zorder=5, label="Launch pad")
    ax.set_xlabel("Apogee East from Pad [m]")
    ax.set_ylabel("Apogee North from Pad [m]")
    ax.set_title("Calisto MC Apogee Dispersion", fontsize=11, fontweight="bold")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)

    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def run_benchmark(
    n_rocketpy: int = 40,
    n_rumoca_serial: int = 200,
    n_rumoca_omp: int = 1000,
    seed: int = 42,
    json_out: Path = METRICS_JSON_PATH,
    plot_out: Path = PLOT_PATH,
    single_flights_path: Path | None = ROCKETPY_METRICS_PATH,
) -> dict[str, Any]:
    cpu_count = max(1, os.cpu_count() or 1)
    cpu_model = _detect_cpu_model()
    bundle = build_calisto_monte_carlo()
    elev_m = float(bundle.environment.elevation)
    plant = CPlant.from_build("rocketpy")
    runner = RocketPyCRunner()
    n_threads_omp = min(cpu_count, max(1, runner.max_threads))

    modes: dict[str, dict[str, Any]] = {}
    with warnings.catch_warnings(), tempfile.TemporaryDirectory() as tmp:
        warnings.simplefilter("ignore", UserWarning)
        td = Path(tmp)

        # Mode 1: RocketPy MonteCarlo (1 CPU core, serial)
        mc_serial = MonteCarlo(
            filename=str(td / "calisto_serial"),
            environment=bundle.stochastic_env,
            rocket=bundle.stochastic_rocket,
            flight=bundle.stochastic_flight,
        )
        t0 = time.perf_counter()
        mc_serial.simulate(
            number_of_simulations=n_rocketpy,
            append=False,
            include_function_data=False,
            parallel=False,
            random_seed=seed,
        )
        rp_ser_wall = time.perf_counter() - t0
        rp_apogees = np.asarray(mc_serial.results["apogee"], dtype=np.float64) - elev_m
        rp_east = np.asarray(mc_serial.results["apogee_x"], dtype=np.float64)
        rp_north = np.asarray(mc_serial.results["apogee_y"], dtype=np.float64)
        rp_t_apo = np.asarray(mc_serial.results["apogee_time"], dtype=np.float64)
        rp_ser_ms = (rp_ser_wall / n_rocketpy) * 1000.0
        modes["rp_serial"] = {
            "label": "RocketPy MonteCarlo (serial)",
            "cpu_cores": 1,
            "n_sims": int(n_rocketpy),
            "sample_wall_s": None,
            "solve_wall_s": rp_ser_wall,
            "total_wall_s": rp_ser_wall,
            "ms_per_sim": rp_ser_ms,
            "sims_per_s": n_rocketpy / rp_ser_wall,
            "projected_1000_s": rp_ser_ms,
            "speedup_vs_rp_serial": 1.0,
            "speedup_vs_rp_parallel": None,
            "apogee_agl_mean_m": float(np.mean(rp_apogees)),
            "apogee_agl_std_m": float(np.std(rp_apogees)),
            "t_apo_mean_s": float(np.mean(rp_t_apo)),
        }
        print(
            f"[rocketpy-mc] RocketPy serial (1c, N={n_rocketpy}): {rp_ser_wall:.2f} s "
            f"({rp_ser_ms:.1f} ms/sim, apogee={np.mean(rp_apogees):.1f} ± {np.std(rp_apogees):.1f} m)"
        )

        # Mode 2: RocketPy MonteCarlo (all CPU cores, multiprocess)
        rp_par_ms: float | None = None
        if cpu_count >= 2:
            mc_par = MonteCarlo(
                filename=str(td / "calisto_parallel"),
                environment=bundle.stochastic_env,
                rocket=bundle.stochastic_rocket,
                flight=bundle.stochastic_flight,
            )
            t0 = time.perf_counter()
            mc_par.simulate(
                number_of_simulations=n_rocketpy,
                append=False,
                include_function_data=False,
                parallel=True,
                n_workers=cpu_count,
                random_seed=seed,
            )
            rp_par_wall = time.perf_counter() - t0
            rp_par_apogees = np.asarray(mc_par.results["apogee"], dtype=np.float64) - elev_m
            rp_par_ms = (rp_par_wall / n_rocketpy) * 1000.0
            modes["rp_parallel"] = {
                "label": "RocketPy MonteCarlo (parallel)",
                "cpu_cores": int(cpu_count),
                "n_sims": int(n_rocketpy),
                "sample_wall_s": None,
                "solve_wall_s": rp_par_wall,
                "total_wall_s": rp_par_wall,
                "ms_per_sim": rp_par_ms,
                "sims_per_s": n_rocketpy / rp_par_wall,
                "projected_1000_s": rp_par_ms,
                "speedup_vs_rp_serial": rp_ser_ms / rp_par_ms,
                "speedup_vs_rp_parallel": 1.0,
                "apogee_agl_mean_m": float(np.mean(rp_par_apogees)),
                "apogee_agl_std_m": float(np.std(rp_par_apogees)),
                "t_apo_mean_s": float(np.mean(np.asarray(mc_par.results["apogee_time"], dtype=np.float64))),
            }
            modes["rp_serial"]["speedup_vs_rp_parallel"] = rp_par_ms / rp_ser_ms
            print(
                f"[rocketpy-mc] RocketPy parallel ({cpu_count}c, N={n_rocketpy}): {rp_par_wall:.2f} s "
                f"({rp_par_ms:.1f} ms/sim, speedup={rp_ser_ms / rp_par_ms:.2f}x vs 1c)"
            )

        # Mode 3: Rumoca C99 + RocketPy Stochastic* sampler (drop-in hybrid, N = n_rocketpy)
        samp_hyb_s, p_hyb, cfg_hyb = _sample_rocketpy_stochastic(bundle, n_rocketpy, seed, plant)
        # Warmup 1 flight
        run_monte_carlo_c99(p_hyb[:1], cfg_hyb[:1], n_threads=1, runner=runner)
        hyb_1c_solve_s, hyb_res = run_monte_carlo_c99(p_hyb, cfg_hyb, n_threads=1, runner=runner)
        hyb_omp_solve_s, _ = run_monte_carlo_c99(p_hyb, cfg_hyb, n_threads=n_threads_omp, runner=runner)
        hyb_apos = np.array([r.apogee_agl_m for r in hyb_res], dtype=np.float64)
        hyb_tapos = np.array([r.apogee_time_s for r in hyb_res], dtype=np.float64)

        hyb_1c_total_s = samp_hyb_s + hyb_1c_solve_s
        hyb_1c_ms = (hyb_1c_total_s / n_rocketpy) * 1000.0
        modes["rumoca_hybrid_1core"] = {
            "label": "Rumoca C99 + RocketPy sampler (1c)",
            "cpu_cores": 1,
            "n_sims": int(n_rocketpy),
            "sample_wall_s": samp_hyb_s,
            "solve_wall_s": hyb_1c_solve_s,
            "total_wall_s": hyb_1c_total_s,
            "ms_per_sim": hyb_1c_ms,
            "solve_ms_per_sim": (hyb_1c_solve_s / n_rocketpy) * 1000.0,
            "sims_per_s": n_rocketpy / hyb_1c_total_s,
            "projected_1000_s": hyb_1c_ms,
            "speedup_vs_rp_serial": rp_ser_ms / hyb_1c_ms,
            "speedup_vs_rp_parallel": (rp_par_ms / hyb_1c_ms) if rp_par_ms else None,
            "apogee_agl_mean_m": float(np.mean(hyb_apos)),
            "apogee_agl_std_m": float(np.std(hyb_apos)),
            "t_apo_mean_s": float(np.mean(hyb_tapos)),
        }
        hyb_omp_total_s = samp_hyb_s + hyb_omp_solve_s
        hyb_omp_ms = (hyb_omp_total_s / n_rocketpy) * 1000.0
        modes["rumoca_hybrid_omp"] = {
            "label": "Rumoca C99 + RocketPy sampler (OpenMP)",
            "cpu_cores": int(n_threads_omp),
            "n_sims": int(n_rocketpy),
            "sample_wall_s": samp_hyb_s,
            "solve_wall_s": hyb_omp_solve_s,
            "total_wall_s": hyb_omp_total_s,
            "ms_per_sim": hyb_omp_ms,
            "solve_ms_per_sim": (hyb_omp_solve_s / n_rocketpy) * 1000.0,
            "sims_per_s": n_rocketpy / hyb_omp_total_s,
            "projected_1000_s": hyb_omp_ms,
            "speedup_vs_rp_serial": rp_ser_ms / hyb_omp_ms,
            "speedup_vs_rp_parallel": (rp_par_ms / hyb_omp_ms) if rp_par_ms else None,
            "apogee_agl_mean_m": float(np.mean(hyb_apos)),
            "apogee_agl_std_m": float(np.std(hyb_apos)),
            "t_apo_mean_s": float(np.mean(hyb_tapos)),
        }
        print(
            f"[rocketpy-mc] Hybrid C99+sampler (N={n_rocketpy}): sample={samp_hyb_s:.2f} s, "
            f"solve 1c={hyb_1c_solve_s*1000:.1f} ms / {n_threads_omp}c={hyb_omp_solve_s*1000:.1f} ms"
        )

        # Modes 4 & 5: Rumoca pure C99 parametric MC (n_rumoca_serial on 1c, n_rumoca_omp on OpenMP)
        n_max = max(n_rumoca_serial, n_rumoca_omp)
        n_cmp = min(n_rumoca_serial, n_rumoca_omp)
        samp_param_s, p_param, cfg_param = _sample_parametric_calisto(bundle, n_max, seed, plant)
        samp_1c_s = samp_param_s * (n_rumoca_serial / n_max)
        samp_omp_s = samp_param_s * (n_rumoca_omp / n_max)
        run_monte_carlo_c99(p_param[:1], cfg_param[:1], n_threads=1, runner=runner)

        param_1c_solve_s, param_res = run_monte_carlo_c99(
            p_param[:n_rumoca_serial], cfg_param[:n_rumoca_serial], n_threads=1, runner=runner
        )
        param_1c_total_s = samp_1c_s + param_1c_solve_s
        param_1c_ms = (param_1c_total_s / n_rumoca_serial) * 1000.0
        rum_1c_apos = np.array([r.apogee_agl_m for r in param_res], dtype=np.float64)
        rum_1c_tapos = np.array([r.apogee_time_s for r in param_res], dtype=np.float64)

        modes["rumoca_param_1core"] = {
            "label": "Rumoca C99 parametric MC (serial)",
            "cpu_cores": 1,
            "n_sims": int(n_rumoca_serial),
            "sample_wall_s": samp_1c_s,
            "solve_wall_s": param_1c_solve_s,
            "total_wall_s": param_1c_total_s,
            "ms_per_sim": param_1c_ms,
            "solve_ms_per_sim": (param_1c_solve_s / n_rumoca_serial) * 1000.0,
            "sims_per_s": n_rumoca_serial / param_1c_total_s,
            "projected_1000_s": param_1c_total_s * (1000.0 / n_rumoca_serial),
            "speedup_vs_rp_serial": rp_ser_ms / param_1c_ms,
            "speedup_vs_rp_parallel": (rp_par_ms / param_1c_ms) if rp_par_ms else None,
            "apogee_agl_mean_m": float(np.mean(rum_1c_apos)),
            "apogee_agl_std_m": float(np.std(rum_1c_apos)),
            "t_apo_mean_s": float(np.mean(rum_1c_tapos)),
        }
        print(
            f"[rocketpy-mc] Rumoca C99 parametric (1c, N={n_rumoca_serial}): total={param_1c_total_s:.3f} s "
            f"(solve={param_1c_solve_s:.3f} s, {param_1c_ms:.2f} ms/sim, speedup={rp_ser_ms / param_1c_ms:.1f}x vs RP 1c)"
        )

        param_omp_solve_s, param_omp_res = run_monte_carlo_c99(
            p_param[:n_rumoca_omp], cfg_param[:n_rumoca_omp], n_threads=n_threads_omp, runner=runner
        )
        param_omp_total_s = samp_omp_s + param_omp_solve_s
        param_omp_ms = (param_omp_total_s / n_rumoca_omp) * 1000.0
        rum_apos = np.array([r.apogee_agl_m for r in param_omp_res], dtype=np.float64)
        rum_east = np.array([r.apogee_east_m for r in param_omp_res], dtype=np.float64)
        rum_north = np.array([r.apogee_north_m for r in param_omp_res], dtype=np.float64)
        rum_tapos = np.array([r.apogee_time_s for r in param_omp_res], dtype=np.float64)
        max_omp_diff = float(np.max(np.abs(rum_apos[:n_cmp] - rum_1c_apos[:n_cmp])))
        modes["rumoca_param_omp"] = {
            "label": "Rumoca C99 parametric MC (OpenMP)",
            "cpu_cores": int(n_threads_omp),
            "n_sims": int(n_rumoca_omp),
            "sample_wall_s": samp_omp_s,
            "solve_wall_s": param_omp_solve_s,
            "total_wall_s": param_omp_total_s,
            "ms_per_sim": param_omp_ms,
            "solve_ms_per_sim": (param_omp_solve_s / n_rumoca_omp) * 1000.0,
            "sims_per_s": n_rumoca_omp / param_omp_total_s,
            "projected_1000_s": param_omp_total_s * (1000.0 / n_rumoca_omp),
            "speedup_vs_rp_serial": rp_ser_ms / param_omp_ms,
            "speedup_vs_rp_parallel": (rp_par_ms / param_omp_ms) if rp_par_ms else None,
            "apogee_agl_mean_m": float(np.mean(rum_apos)),
            "apogee_agl_std_m": float(np.std(rum_apos)),
            "t_apo_mean_s": float(np.mean(rum_tapos)),
            "max_omp_vs_serial_apo_diff_m": max_omp_diff,
        }
        print(
            f"[rocketpy-mc] Rumoca C99 parametric ({n_threads_omp}c OpenMP, N={n_rumoca_omp}): "
            f"total={param_omp_total_s:.3f} s (solve={param_omp_solve_s:.3f} s, {param_omp_ms:.2f} ms/sim, "
            f"speedup={((rp_par_ms / param_omp_ms) if rp_par_ms else 0.0):.1f}x vs RP {cpu_count}c, "
            f"omp_diff={max_omp_diff:.2e} m)"
        )

    _make_benchmark_plot(
        plot_path=plot_out,
        cpu_count=cpu_count,
        modes=modes,
        rp_apogees=rp_apogees,
        rp_east=rp_east,
        rp_north=rp_north,
        rum_apogees=rum_apos,
        rum_east=rum_east,
        rum_north=rum_north,
        single_flights_path=single_flights_path,
    )

    payload = _clean_json({
        "rocketpy_version": importlib.metadata.version("rocketpy"),
        "cpu_count": int(cpu_count),
        "cpu_model": cpu_model,
        "omp_max_threads": int(n_threads_omp),
        "n_rocketpy": int(n_rocketpy),
        "n_rumoca_serial": int(n_rumoca_serial),
        "n_rumoca_omp": int(n_rumoca_omp),
        "seed": int(seed),
        "calisto_nominal": {
            "apogee_agl_m": float(bundle.nominal_flight.apogee - elev_m),
            "t_apo_s": float(bundle.nominal_flight.apogee_time),
            "elevation_m": elev_m,
        },
        "modes": modes,
    })
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[rocketpy-mc] wrote {json_out} and {plot_out}")
    return payload  # type: ignore[return-value]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-rocketpy", type=int, default=40)
    parser.add_argument("--n-rumoca-serial", type=int, default=200)
    parser.add_argument("--n-rumoca-omp", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json-out", type=Path, default=METRICS_JSON_PATH)
    parser.add_argument("--plot-out", type=Path, default=PLOT_PATH)
    parser.add_argument("--rocketpy-metrics", type=Path, default=ROCKETPY_METRICS_PATH)
    args = parser.parse_args()
    run_benchmark(
        n_rocketpy=args.n_rocketpy,
        n_rumoca_serial=args.n_rumoca_serial,
        n_rumoca_omp=args.n_rumoca_omp,
        seed=args.seed,
        json_out=args.json_out,
        plot_out=args.plot_out,
        single_flights_path=args.rocketpy_metrics,
    )


if __name__ == "__main__":
    main()
