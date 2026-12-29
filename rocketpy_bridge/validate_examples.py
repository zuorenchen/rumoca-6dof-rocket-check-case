#!/usr/bin/env python3
"""Validate Rumoca 6-DoF ECI/WGS-84/J2 ascent simulations against real RocketPy flight telemetry."""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rocketpy import Flight

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "python"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from c_plant_wrapper import CPlant

from rocketpy_bridge._common import (
    PLOTS_DIR,
    RESULTS_DIR,
    haversine_m,
    lla_to_local_en_m,
    median_timed_runs,
    runtime_env_metadata,
    write_json_report,
)
from rocketpy_bridge.c_runner import RocketPyCRunner, run_ascent_c99
from rocketpy_bridge.examples import (
    MeasuredAscent,
    RocketPyFlightCase,
    build_all_examples,
)
from rocketpy_bridge.extractor import extract_rocketpy_params
from rocketpy_bridge.rumoca_flight import RumocaAscentFlight

METRICS_JSON_PATH = RESULTS_DIR / "rocketpy_metrics.json"
PLOT_PATH = PLOTS_DIR / "rocketpy_ascent_validation.png"
CAMOES_PLOT_PATH = PLOTS_DIR / "rocketpy_camoes_gnss.png"


@dataclass
class AscentMetrics:
    """Comparison metrics strictly against real measured ascent telemetry."""

    key: str
    name: str
    apogee_sim_m: float
    apogee_meas_m: float
    apogee_abs_err_m: float
    apogee_rel_err_pct: float
    t_apo_sim_s: float
    t_apo_meas_s: float
    t_apo_err_s: float
    alt_rmse_m: float
    vz_max_sim: float
    vz_max_meas: float | None
    vz_rmse: float | None
    az_max_sim: float
    az_max_meas: float | None
    az_rmse: float | None
    az_coast_rmse: float | None
    gnss_horiz_rmse_m: float | None
    gnss_apo_err_m: float | None
    out_of_rail_time_s: float
    out_of_rail_vel_m_s: float
    max_mach: float
    max_alpha_deg: float
    solve_time_ms: float
    rtf: float
    n_surfaces: int
    has_air_brakes: bool
    extract_time_ms: float | None = None
    rp_solve_time_ms: float | None = None
    rp_rtf: float | None = None
    rp_apogee_m: float | None = None
    rp_t_apo_s: float | None = None
    c99_solve_time_ms: float | None = None
    c99_rtf: float | None = None
    c99_apogee_m: float | None = None
    c99_t_apo_s: float | None = None
    c99_n_rhs: int | None = None
    c99_speedup_vs_rp: float | None = None
    py_speedup_vs_rp: float | None = None
    py_solver: str = "LSODA"
    py_nfev: int | None = None


def compare_with_telemetry(key: str, name: str, flight: RumocaAscentFlight, measured: MeasuredAscent) -> AscentMetrics:
    """Compare a `RumocaAscentFlight` strictly against measured ascent telemetry."""
    apogee_meas_m = float(np.max(measured.alt_agl))
    idx_apo_m = int(np.argmax(measured.alt_agl))
    t_apo_meas_s = float(measured.t[idx_apo_m])
    t_end = min(float(flight.t[-1]), t_apo_meas_s)

    mask = (measured.t >= float(flight.t[0])) & (measured.t <= t_end)
    t_cmp = measured.t[mask]
    alt_sim_cmp = np.asarray(flight.altitude_agl(t_cmp), dtype=np.float64)
    alt_rmse_m = float(np.sqrt(np.mean((alt_sim_cmp - measured.alt_agl[mask]) ** 2)))

    vz_max_meas: float | None = None
    vz_rmse: float | None = None
    if measured.vz is not None:
        vz_max_meas = float(np.max(measured.vz))
        vz_sim_cmp = np.asarray(flight.vz_at(t_cmp), dtype=np.float64)
        vz_rmse = float(np.sqrt(np.mean((vz_sim_cmp - measured.vz[mask]) ** 2)))

    az_max_meas: float | None = None
    az_rmse: float | None = None
    az_coast_rmse: float | None = None
    if measured.az is not None:
        az_max_meas = float(np.max(measured.az))
        az_sim_cmp = np.asarray(flight.az_at(t_cmp), dtype=np.float64)
        az_meas_cmp = measured.az[mask]
        az_rmse = float(np.sqrt(np.mean((az_sim_cmp - az_meas_cmp) ** 2)))
        coast_mask = t_cmp >= (flight.extracted.burn_end_s + 1.5)
        if np.any(coast_mask):
            az_coast_rmse = float(np.sqrt(np.mean((az_sim_cmp[coast_mask] - az_meas_cmp[coast_mask]) ** 2)))

    gnss_horiz_rmse_m: float | None = None
    gnss_apo_err_m: float | None = None
    if measured.gnss_t is not None and measured.gnss_lat is not None and measured.gnss_lon is not None:
        g_mask = (measured.gnss_t >= float(flight.t[0])) & (measured.gnss_t <= t_end)
        if np.any(g_mask):
            gt = measured.gnss_t[g_mask]
            lat_sim = np.asarray(flight.latitude_at(gt), dtype=np.float64)
            lon_sim = np.asarray(flight.longitude_at(gt), dtype=np.float64)
            d_horiz = haversine_m(lat_sim, lon_sim, measured.gnss_lat[g_mask], measured.gnss_lon[g_mask])
            gnss_horiz_rmse_m = float(np.sqrt(np.mean(d_horiz * d_horiz)))
            gnss_apo_err_m = float(d_horiz[-1])

    apo_abs_err = flight.apogee_agl - apogee_meas_m
    apo_rel_err = 100.0 * apo_abs_err / apogee_meas_m if apogee_meas_m > 0.0 else math.nan
    post_rail = flight.t >= flight.out_of_rail_time
    max_alpha = float(np.max(flight.alpha_deg[post_rail])) if np.any(post_rail) else 0.0

    return AscentMetrics(
        key=key,
        name=name,
        apogee_sim_m=flight.apogee_agl,
        apogee_meas_m=apogee_meas_m,
        apogee_abs_err_m=apo_abs_err,
        apogee_rel_err_pct=apo_rel_err,
        t_apo_sim_s=flight.apogee_time,
        t_apo_meas_s=t_apo_meas_s,
        t_apo_err_s=flight.apogee_time - t_apo_meas_s,
        alt_rmse_m=alt_rmse_m,
        vz_max_sim=flight.max_vz,
        vz_max_meas=vz_max_meas,
        vz_rmse=vz_rmse,
        az_max_sim=flight.max_az,
        az_max_meas=az_max_meas,
        az_rmse=az_rmse,
        az_coast_rmse=az_coast_rmse,
        gnss_horiz_rmse_m=gnss_horiz_rmse_m,
        gnss_apo_err_m=gnss_apo_err_m,
        out_of_rail_time_s=flight.out_of_rail_time,
        out_of_rail_vel_m_s=flight.out_of_rail_velocity,
        max_mach=float(np.max(flight.mach)),
        max_alpha_deg=max_alpha,
        solve_time_ms=flight.solve_time_s * 1000.0,
        rtf=flight.rtf,
        n_surfaces=len(flight.extracted.surface_names),
        has_air_brakes=len(flight.extracted.air_brakes) > 0,
        py_solver=flight.ode_solver,
        py_nfev=flight.nfev,
    )


def make_comparison_plot(
    results: list[tuple[RocketPyFlightCase, RumocaAscentFlight, AscentMetrics]],
    plot_path: Path = PLOT_PATH,
) -> None:
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    fig.suptitle("Rumoca 6-DoF ECI/WGS-84/J2 vs Measured RocketPy Flight Ascent Telemetry", fontsize=14, fontweight="bold")

    for ax, (case, flight, m) in zip(axes.flat, results, strict=False):
        ax.plot(case.measured.t, case.measured.alt_agl, "k--", linewidth=1.8, label="Measured z_AGL")
        ax.plot(flight.t, flight.alt_agl, color="#1f77b4", linewidth=2.0, label="Rumoca 6-DoF z_AGL")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Altitude AGL [m]", color="#1f77b4")
        ax.tick_params(axis="y", labelcolor="#1f77b4")
        ax.grid(True, alpha=0.3)

        title_suffix = " (+ AirBrakes F_aero_ext_bx)" if m.has_air_brakes else ""
        ax.set_title(f"{case.name}{title_suffix}", fontsize=11, fontweight="bold")

        annot = (
            f"Apogee: {m.apogee_sim_m:.1f} m vs {m.apogee_meas_m:.1f} m ({m.apogee_rel_err_pct:+.2f}%)\n"
            f"t_apo: {m.t_apo_sim_s:.2f} s vs {m.t_apo_meas_s:.2f} s ({m.t_apo_err_s:+.2f} s)\n"
            f"z RMSE: {m.alt_rmse_m:.1f} m | {m.solve_time_ms:.0f} ms ({m.rtf:.0f}× RT)"
        )
        if m.az_coast_rmse is not None:
            annot += f"\nCoast a_z RMSE: {m.az_coast_rmse:.1f} m/s²"
        if m.gnss_horiz_rmse_m is not None:
            annot += f"\nGNSS horiz RMSE: {m.gnss_horiz_rmse_m:.1f} m"
        ax.text(
            0.03,
            0.97,
            annot,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.2,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.88, "edgecolor": "#cccccc"},
        )

        handles, labels = ax.get_legend_handles_labels()
        if case.measured.vz is not None:
            ax2 = ax.twinx()
            ax2.plot(case.measured.t, case.measured.vz, ":", color="#d62728", linewidth=1.4, label="Measured v_z")
            ax2.plot(flight.t, flight.vz, color="#ff7f0e", linewidth=1.5, alpha=0.85, label="Rumoca v_z")
            ax2.set_ylabel("Vertical Velocity [m/s]", color="#d62728")
            ax2.tick_params(axis="y", labelcolor="#d62728")
            h2, l2 = ax2.get_legend_handles_labels()
            handles += h2
            labels += l2
        elif case.measured.az is not None:
            ax2 = ax.twinx()
            ax2.plot(case.measured.t, case.measured.az, ":", color="#d62728", linewidth=1.2, alpha=0.85, label="Measured a_z (LPF)")
            ax2.plot(flight.t, flight.az, color="#ff7f0e", linewidth=1.4, alpha=0.85, label="Rumoca a_z")
            ax2.set_ylabel("Vertical Accel [m/s²]", color="#d62728")
            ax2.tick_params(axis="y", labelcolor="#d62728")
            h2, l2 = ax2.get_legend_handles_labels()
            handles += h2
            labels += l2

        ax.legend(handles, labels, loc="lower right", fontsize=8)

    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def make_camoes_gnss_plot(
    case: RocketPyFlightCase,
    flight: RumocaAscentFlight,
    metrics: AscentMetrics,
    plot_path: Path = CAMOES_PLOT_PATH,
) -> None:
    """Plot Camões 3D GNSS ground track (E/N vs pad) and AirBrakes deployment + axial drag."""
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), constrained_layout=True)
    fig.suptitle(f"{case.name} — GNSS Ground Track & AirBrakes External Aero Injection", fontsize=13, fontweight="bold")

    ax = axes[0]
    ext = flight.extracted
    e_sim, n_sim = lla_to_local_en_m(
        flight.lat_deg,
        flight.lon_deg,
        ext.lat_deg,
        ext.lon_deg,
        ext.elevation_m,
        spherical_earth=flight.use_spherical_earth,
    )
    ax.plot(e_sim, n_sim, color="#1f77b4", lw=2.0, label="Rumoca 6-DoF")
    ax.scatter([0.0], [0.0], color="black", marker="^", s=60, zorder=5, label="Launch pad")
    ax.scatter([e_sim[-1]], [n_sim[-1]], color="#1f77b4", marker="o", s=55, zorder=5, label="Rumoca apogee")

    if case.measured.gnss_lat is not None and case.measured.gnss_lon is not None:
        e_gnss, n_gnss = lla_to_local_en_m(
            case.measured.gnss_lat,
            case.measured.gnss_lon,
            ext.lat_deg,
            ext.lon_deg,
            ext.elevation_m,
            spherical_earth=flight.use_spherical_earth,
        )
        ax.plot(e_gnss, n_gnss, "k--", lw=1.6, label="Measured GNSS (12 sat)")
        ax.scatter([e_gnss[-1]], [n_gnss[-1]], color="#d62728", marker="x", s=65, lw=2.0, zorder=5, label="GNSS apogee")

    ax.set_xlabel("East from Pad [m]")
    ax.set_ylabel("North from Pad [m]")
    ax.set_title("Horizontal Ascent Track (Launch → Apogee)", fontsize=11, fontweight="bold")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3)
    if metrics.gnss_horiz_rmse_m is not None:
        ax.text(
            0.03,
            0.04,
            f"Horiz RMSE: {metrics.gnss_horiz_rmse_m:.1f} m\nApogee offset: {metrics.gnss_apo_err_m:.1f} m",
            transform=ax.transAxes,
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88, "edgecolor": "#cccccc"},
        )
    ax.legend(loc="best", fontsize=8)

    ax = axes[1]
    t_arr = flight.t
    if case.air_brakes_schedule is not None:
        deploy = np.array([float(case.air_brakes_schedule(float(ti))) for ti in t_arr], dtype=np.float64)
    else:
        deploy = np.zeros_like(t_arr)
    drag_n = np.abs(flight.F_aero_b[:, 0])

    l1 = ax.step(t_arr, deploy, where="post", color="#2ca02c", lw=1.8, label="AirBrakes deploy (actuation.csv)")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Deployment Level [0–1]", color="#2ca02c")
    ax.set_ylim(-0.05, 1.15)
    ax.tick_params(axis="y", labelcolor="#2ca02c")
    ax.grid(True, alpha=0.3)
    ax.set_title("AirBrakes Actuation & Axial Drag (F_aero_ext_bx)", fontsize=11, fontweight="bold")

    ax2 = ax.twinx()
    ax2.grid(False)
    l2 = ax2.plot(t_arr, drag_n, color="#ff7f0e", lw=1.8, label="Total Axial Drag |F_aero_x| [N]")
    ax2.set_ylabel("Axial Drag Force [N]", color="#ff7f0e")
    ax2.tick_params(axis="y", labelcolor="#ff7f0e")
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=8)

    fig.savefig(plot_path, dpi=150)
    plt.close(fig)


def write_metrics_json(metrics: list[AscentMetrics], json_path: Path = METRICS_JSON_PATH) -> None:
    write_json_report(
        json_path,
        {
            **runtime_env_metadata(),
            "flights": [asdict(m) for m in metrics],
        },
    )


def _run_rocketpy_once(case: RocketPyFlightCase) -> tuple[Flight, float]:
    t0 = time.perf_counter()
    rp_fl = Flight(
        rocket=case.rocket,
        environment=case.environment,
        rail_length=case.rail_length,
        inclination=case.inclination,
        heading=case.heading,
        terminate_on_apogee=True,
    )
    return rp_fl, (time.perf_counter() - t0) * 1000.0


def run_validation(
    write_outputs: bool = True,
    json_out: Path | None = METRICS_JSON_PATH,
) -> list[tuple[RocketPyFlightCase, RumocaAscentFlight, AscentMetrics]]:
    """Build and simulate all 4 official RocketPy flights on Rumoca 6-DoF."""
    cases = build_all_examples()
    plant = CPlant.from_build("rocketpy")
    runner = RocketPyCRunner()
    results: list[tuple[RocketPyFlightCase, RumocaAscentFlight, AscentMetrics]] = []

    for case in cases:
        t_apo_meas = float(case.measured.t[int(np.argmax(case.measured.alt_agl))])
        max_time = max(45.0, t_apo_meas * 1.8)

        # 1. One-time parameter extraction timing
        t0 = time.perf_counter()
        ext = extract_rocketpy_params(case.rocket, case.environment, rail_length=case.rail_length)
        extract_ms = (time.perf_counter() - t0) * 1000.0

        # 2. RocketPy ascent-only baseline (1 warmup + 2 timed runs, median of timed runs)
        (rp_fl, _), rp_ms = median_timed_runs(lambda c=case: _run_rocketpy_once(c), lambda pair: pair[1])
        rp_t_apo = float(rp_fl.apogee_time)
        rp_apo_agl = float(rp_fl.apogee - case.environment.elevation)
        rp_rtf = (rp_t_apo / (rp_ms / 1000.0)) if rp_ms > 0.0 else math.inf

        # 3. Rumoca Python/LSODA + compiled C plant (1 warmup + 2 timed runs, median of timed runs)
        flight, py_ms = median_timed_runs(
            lambda c=case, e=ext, mt=max_time: RumocaAscentFlight(
                rocket=c.rocket,
                environment=c.environment,
                rail_length=c.rail_length,
                inclination=c.inclination,
                heading=c.heading,
                max_time=mt,
                air_brakes_schedule=c.air_brakes_schedule,
                coast_knots=c.coast_knots,
                plant=plant,
                extracted=e,
            ),
            lambda fl: fl.solve_time_s * 1000.0,
        )
        m = compare_with_telemetry(case.key, case.name, flight, case.measured)
        m.solve_time_ms = py_ms
        ascent_dur = max(0.0, flight.apogee_time - flight.out_of_rail_time)
        m.rtf = (ascent_dur / (py_ms / 1000.0)) if py_ms > 0.0 else math.inf

        # 4. Rumoca pure-C99 adaptive DOPRI5 runner (1 warmup + 5 timed runs)
        c99 = run_ascent_c99(
            extracted=ext,
            rail_length=case.rail_length,
            inclination=case.inclination,
            heading=case.heading,
            max_time=max_time,
            air_brakes_schedule=case.air_brakes_schedule,
            coast_knots=case.coast_knots,
            n_warmup=1,
            n_repeats=5,
            runner=runner,
            plant=plant,
        )

        m.extract_time_ms = extract_ms
        m.rp_solve_time_ms = rp_ms
        m.rp_rtf = rp_rtf
        m.rp_apogee_m = rp_apo_agl
        m.rp_t_apo_s = rp_t_apo
        m.c99_solve_time_ms = c99.solve_time_ms
        m.c99_rtf = c99.rtf
        m.c99_apogee_m = c99.apogee_agl_m
        m.c99_t_apo_s = c99.apogee_time_s
        m.c99_n_rhs = c99.n_rhs_evals
        m.c99_speedup_vs_rp = (rp_ms / c99.solve_time_ms) if c99.solve_time_ms > 0.0 else None
        m.py_speedup_vs_rp = (rp_ms / m.solve_time_ms) if m.solve_time_ms > 0.0 else None

        results.append((case, flight, m))
        print(
            f"[rocketpy-validate] {m.name}: apogee {m.apogee_sim_m:.1f} vs {m.apogee_meas_m:.1f} m "
            f"({m.apogee_rel_err_pct:+.2f}%), t_apo {m.t_apo_sim_s:.2f} vs {m.t_apo_meas_s:.2f} s, "
            f"z_RMSE={m.alt_rmse_m:.1f} m | "
            f"RP={rp_ms:.1f} ms, Py/LSODA={m.solve_time_ms:.1f} ms ({m.py_speedup_vs_rp:.1f}x vs RP), "
            f"C99={c99.solve_time_ms:.2f} ms ({m.c99_speedup_vs_rp:.1f}x vs RP, C99-Py={c99.apogee_agl_m - m.apogee_sim_m:+.2f} m)"
        )

    if write_outputs:
        metrics_list = [r[2] for r in results]
        make_comparison_plot(results)
        camoes_entry = next((r for r in results if r[0].key == "camoes"), None)
        if camoes_entry is not None:
            make_camoes_gnss_plot(*camoes_entry)
        if json_out is not None:
            write_metrics_json(metrics_list, json_out)
        json_note = f" and {json_out.relative_to(REPO_ROOT)}" if (json_out is not None and json_out.is_relative_to(REPO_ROOT)) else ""
        print(f"[rocketpy-validate] wrote plots to {PLOT_PATH.parent.relative_to(REPO_ROOT)}{json_note}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json-out",
        default=str(METRICS_JSON_PATH),
        help="Write RocketPy validation metrics JSON to this path (empty string disables).",
    )
    cli_args = parser.parse_args()
    run_validation(
        write_outputs=True,
        json_out=Path(cli_args.json_out) if cli_args.json_out else None,
    )
