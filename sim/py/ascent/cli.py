"""CLI entrypoint and JSON summary writers for two-stage ascent-to-orbit verification."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from controller.gnc import NavFilterKind
from sim.py.ascent.closed_loop import run_closed_loop_ascent_to_orbit
from sim.py.ascent.open_loop import run_launch_continuation, write_trajectory_csv
from sim.py.ascent.plots import (
    make_ascent_to_orbit_plot,
    make_flex_slosh_plot,
    make_gnc_diagnostics_plot,
    make_tvc_command_plot,
)
from sim.py.plant_wrapper import CPlant

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
RESULTS_DIR = REPO_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"


def _clean_num(val: float | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _summarize_run(res: dict[str, Any]) -> dict[str, Any]:
    bo = {k: _clean_num(v) for k, v in res["burnout_elements"].items()}
    return {
        "pitch_deg": _clean_num(res["pitch_deg"]),
        "coast_s": _clean_num(res["coast_s"]),
        "t_bo1": _clean_num(res["t_bo1"]),
        "t_stage": _clean_num(res["t_stage"]),
        "t_bo2": _clean_num(res["t_bo2"]),
        "burnout_elements": bo,
        "impacted": bool(res["impacted"]),
        "t_impact": _clean_num(res["t_impact"]),
        "n_orbits": _clean_num(res["n_orbits"]),
        "min_orb_alt_km": _clean_num(res["min_orb_alt_km"]),
        "max_orb_alt_km": _clean_num(res["max_orb_alt_km"]),
        "rel_e_j2_drift": _clean_num(res["rel_e_j2_drift"]),
        "rel_h_drift": _clean_num(res["rel_h_drift"]),
        "max_q_err_orb": _clean_num(res["max_q_err_orb"]),
        "solve_ms": _clean_num(res["solve_ms"]),
        "solve_rtf": _clean_num(res["solve_rtf"]),
    }


def _summarize_gnc_run(res: dict[str, Any]) -> dict[str, Any]:
    bo = {k: _clean_num(v) for k, v in res["burnout_elements"].items()}
    return {
        "vehicle": res.get("vehicle", "nesc"),
        "enable_throttle": bool(res.get("enable_throttle", False)),
        "enable_slosh": bool(res.get("enable_slosh", False)),
        "enable_flex": bool(res.get("enable_flex", False)),
        "notch_enabled": bool(res.get("notch_enabled", False)),
        "nav_filter": res["nav_filter"],
        "imu_name": res["imu_name"],
        "gps_name": res["gps_name"],
        "target_alt_km": _clean_num(res["target_alt_km"]),
        "t_bo1": _clean_num(res["t_bo1"]),
        "coast_s": _clean_num(res["coast_s"]),
        "t_stage": _clean_num(res["t_stage"]),
        "t_bo2": _clean_num(res["t_bo2"]),
        "burnout_elements": bo,
        "impacted": bool(res["impacted"]),
        "t_impact": _clean_num(res["t_impact"]),
        "n_orbits": _clean_num(res["n_orbits"]),
        "min_orb_alt_km": _clean_num(res["min_orb_alt_km"]),
        "max_orb_alt_km": _clean_num(res["max_orb_alt_km"]),
        "rel_e_j2_drift": _clean_num(res["rel_e_j2_drift"]),
        "rel_h_drift": _clean_num(res["rel_h_drift"]),
        "max_q_err_orb": _clean_num(res["max_q_err_orb"]),
        "max_tvc_deg": _clean_num(res["max_tvc_deg"]),
        "max_qbar_kpa": _clean_num(res["max_qbar_kpa"]),
        "max_aoa_deg": _clean_num(res["max_aoa_deg"]),
        "max_ax_g": _clean_num(res.get("max_ax_g", 0.0)),
        "prop_margin_kg": _clean_num(res.get("prop_margin_kg", 0.0)),
        "max_slosh_disp_m": _clean_num(res.get("max_slosh_disp_m", 0.0)),
        "max_flex_tip_m": _clean_num(res.get("max_flex_tip_m", 0.0)),
        "gems_peak_deg": _clean_num(res["gems_peak_deg"]),
        "sat_accel_count": int(res["sat_accel_count"]),
        "sat_gyro_count": int(res["sat_gyro_count"]),
        "nav_pos_rmse_m": _clean_num(res["nav_pos_rmse_m"]),
        "nav_vel_rmse_mps": _clean_num(res["nav_vel_rmse_mps"]),
        "nav_att_rmse_deg": _clean_num(res["nav_att_rmse_deg"]),
        "nav_bo_pos_err_m": _clean_num(res["nav_bo_pos_err_m"]),
        "nav_bo_vel_err_mps": _clean_num(res["nav_bo_vel_err_mps"]),
        "nav_bo_att_err_deg": _clean_num(res["nav_bo_att_err_deg"]),
        "nav_pos_3sig_pct": _clean_num(res["nav_pos_3sig_pct"]),
        "nav_vel_3sig_pct": _clean_num(res["nav_vel_3sig_pct"]),
        "nav_att_3sig_pct": _clean_num(res["nav_att_3sig_pct"]),
        "ascent_wall_s": _clean_num(res["ascent_wall_s"]),
        "ascent_rtf": _clean_num(res["ascent_rtf"]),
        "orbit_solve_ms": _clean_num(res["orbit_solve_ms"]),
        "total_s": _clean_num(res["total_s"]),
        "solve_rtf": _clean_num(res["solve_rtf"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run two-stage rocket ascent-to-orbit continuation simulation.")
    parser.add_argument(
        "--vehicle",
        choices=("nesc", "two_stage_lv", "both"),
        default="nesc",
        help="Vehicle configuration to simulate (default: nesc).",
    )
    parser.add_argument("--pitch-deg", type=float, default=54.0, help="Open-loop orbital launch initial pitch [deg].")
    parser.add_argument("--coast-s", type=float, default=160.0, help="Open-loop S1-to-S2 coast duration [s].")
    parser.add_argument("--t-end", type=float, default=28800.0, help="Total simulation horizon [s] (default 8 h).")
    parser.add_argument(
        "--nav-filter",
        choices=("mekf", "ukf", "both", "none"),
        default="both",
        help="Closed-loop GNC navigation filter(s) to execute.",
    )
    parser.add_argument("--target-alt-km", type=float, default=370.0, help="Closed-loop circular orbit target [km] (NESC).")
    parser.add_argument("--wind-e0", type=float, default=0.0, help="East crosswind perturbation [m/s].")
    parser.add_argument("--pad-tilt-deg", type=float, default=0.0, help="Launch pad tilt perturbation [deg].")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic sensor noise RNG seed.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=RESULTS_DIR / "ascent_to_orbit_rumoca.csv",
        help="Output CSV path for the orbital launch trajectory.",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=PLOTS_DIR / "ascent_to_orbit.png",
        help="Output PNG path for the comparison/diagnostics figure.",
    )
    parser.add_argument(
        "--gnc-plot",
        type=Path,
        default=PLOTS_DIR / "ascent_to_orbit_gnc.png",
        help="Output PNG path for the closed-loop GNC diagnostics figure.",
    )
    parser.add_argument(
        "--tvc-plot",
        type=Path,
        default=PLOTS_DIR / "ascent_to_orbit_tvc.png",
        help="Output PNG path for the dedicated TVC command & actuator response figure.",
    )
    parser.add_argument(
        "--flex-slosh-plot",
        type=Path,
        default=PLOTS_DIR / "two_stage_lv_flex_slosh.png",
        help="Output PNG path for the TwoStageLV flex/slosh/throttle diagnostics figure.",
    )
    parser.add_argument(
        "--json-out",
        default=str(RESULTS_DIR / "ascent_to_orbit_metrics.json"),
        help="Output JSON metrics path (empty string disables).",
    )
    args = parser.parse_args()

    filters: list[NavFilterKind] = []
    if args.nav_filter != "none":
        filters = ["mekf", "ukf"] if args.nav_filter == "both" else [args.nav_filter]

    payload: dict[str, Any] = {}
    nom = orb = None
    gnc_runs: list[dict[str, Any]] = []

    if args.vehicle in ("nesc", "both"):
        plant = CPlant.from_build("rocket")
        nom = run_launch_continuation(pitch_deg=55.22, coast_s=96.79, t_end=args.t_end, stop_on_impact=True, plant=plant)
        orb = run_launch_continuation(
            pitch_deg=args.pitch_deg, coast_s=args.coast_s, t_end=args.t_end, stop_on_impact=True, plant=plant
        )
        payload["nominal"] = _summarize_run(nom)
        payload["orbital"] = _summarize_run(orb)
        for nf in filters:
            res = run_closed_loop_ascent_to_orbit(
                vehicle="nesc",
                nav_filter=nf,
                target_alt_km=args.target_alt_km,
                t_end=args.t_end,
                wind_e0_mps=args.wind_e0,
                pad_tilt_deg=args.pad_tilt_deg,
                seed=args.seed,
                plant=plant,
            )
            gnc_runs.append(res)
            payload[f"gnc_{nf}"] = _summarize_gnc_run(res)

        primary_gnc = gnc_runs[0] if gnc_runs else None
        write_trajectory_csv(args.csv, primary_gnc if primary_gnc is not None else orb)
        make_ascent_to_orbit_plot(nom, orb, args.plot, closed_loop=primary_gnc)
        if gnc_runs:
            make_gnc_diagnostics_plot(gnc_runs, args.gnc_plot)
            make_tvc_command_plot(gnc_runs, args.tvc_plot)

    el_runs: list[dict[str, Any]] = []
    if args.vehicle in ("two_stage_lv", "both"):
        for nf in (filters or ["mekf"]):
            res = run_closed_loop_ascent_to_orbit(
                vehicle="two_stage_lv",
                nav_filter=nf,
                t_end=args.t_end,
                wind_e0_mps=args.wind_e0,
                pad_tilt_deg=args.pad_tilt_deg,
                seed=args.seed,
                enable_throttle=True,
                enable_slosh=True,
                enable_flex=True,
                notch_enabled=True,
            )
            el_runs.append(res)
            payload[f"two_stage_lv_{nf}"] = _summarize_gnc_run(res)
        make_flex_slosh_plot(el_runs, args.flex_slosh_plot)

    if args.json_out:
        jpath = Path(args.json_out)
        jpath.parent.mkdir(parents=True, exist_ok=True)
        jpath.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    if nom is not None and orb is not None:
        bo_nom = nom["burnout_elements"]
        bo_orb = orb["burnout_elements"]
        print("=== Two-Stage Rocket Ascent-to-Orbit Verification (RocketPlant6DOF) ===")
        print(
            f"  Nominal Case 17 (55.22 deg, 96.79 s coast): "
            f"burnout alt={bo_nom['alt_km']:.1f} km, v={bo_nom['v_mag_mps']:.1f} m/s, fpa={bo_nom['fpa_deg']:.2f} deg, "
            f"e={bo_nom['ecc']:.4f}, hp={bo_nom['hp_km']:.1f} km, ha={bo_nom['ha_km']:.1f} km "
            f"-> re-entry at t={nom['t_impact']:.1f} s ({nom['t_impact']/60:.1f} min)"
        )
        print(
            f"  Open-Loop Orbit ({orb['pitch_deg']:.2f} deg, {orb['coast_s']:.2f} s coast): "
            f"e={bo_orb['ecc']:.4f}, hp={bo_orb['hp_km']:.1f} km, ha={bo_orb['ha_km']:.1f} km, "
            f"{orb['n_orbits']:.2f} orbits, solve={orb['solve_ms']:.1f} ms"
        )
        for r in gnc_runs:
            bo = r["burnout_elements"]
            print(
                f"  Closed-Loop {r['nav_filter'].upper()} (LN200S + TR2S_LEO_LV, 5 Hz / ±15 deg TVC): "
                f"t_bo1={r['t_bo1']:.2f} s, coast={r['coast_s']:.2f} s, t_bo2={r['t_bo2']:.2f} s"
            )
            print(
                f"    Orbit: hp={bo['hp_km']:.1f} km x ha={bo['ha_km']:.1f} km, e={bo['ecc']:.5f}, "
                f"inc={bo['inc_deg']:.3f} deg, {r['n_orbits']:.2f} orbits, impacted={r['impacted']}"
            )
            print(
                f"    Nav RMSE: pos={r['nav_pos_rmse_m']:.2f} m (3σ={r['nav_pos_3sig_pct']:.1f}%), "
                f"vel={r['nav_vel_rmse_mps']:.3f} m/s, att={r['nav_att_rmse_deg']:.3f} deg | "
                f"peak TVC={r['max_tvc_deg']:.2f} deg, max q̄={r['max_qbar_kpa']:.1f} kPa, "
                f"GEMS={r['gems_peak_deg']:.1f} deg, sat=({r['sat_accel_count']},{r['sat_gyro_count']}), "
                f"ascent={r['ascent_wall_s']:.2f} s ({r['ascent_rtf']:.1f}x RT), "
                f"orbit={r['orbit_solve_ms']:.1f} ms, "
                f"total={r['total_s']:.2f} s ({r['solve_rtf']:.0f}x RT)"
            )

    if el_runs:
        print("=== TwoStageLV-Class LOX/RP-1 42-State Closed-Loop Verification ===")
        for r in el_runs:
            bo = r["burnout_elements"]
            print(
                f"  TwoStageLV {r['nav_filter'].upper()} (flex+slosh+throttle+notch): "
                f"t_bo1={r['t_bo1']:.2f} s, coast={r['coast_s']:.2f} s, t_bo2={r['t_bo2']:.2f} s"
            )
            print(
                f"    Orbit: hp={bo['hp_km']:.1f} km x ha={bo['ha_km']:.1f} km, e={bo['ecc']:.5f}, "
                f"min_orb={r['min_orb_alt_km']:.1f} km, {r['n_orbits']:.2f} orbits, impacted={r['impacted']}"
            )
            print(
                f"    Limits: margin={r['prop_margin_kg']:.1f} kg, max_ax={r['max_ax_g']:.2f} g, "
                f"qbar={r['max_qbar_kpa']:.1f} kPa, slosh={r['max_slosh_disp_m']*1e3:.1f} mm, "
                f"flex_tip={r['max_flex_tip_m']*1e3:.2f} mm, RMSE={r['nav_pos_rmse_m']:.2f} m"
            )
