#!/usr/bin/env python3
"""Two-stage rocket ascent-to-orbit continuation simulation using RocketPlant6DOF.

Extends the NESC Atmos 17 two-stage rocket past t = 200 s to verify end-to-end
launch-to-orbit simulation capability and long-horizon orbital stability in the
unmodified 14-state RocketPlant6DOF model (no ground-truth comparison required):

1. Nominal NESC Case 17 continuation (pitch = 55.22 deg, coast = 96.79 s):
   reaches ~6,975 km apogee but has a steep burnout flight-path angle (~20.6 deg),
   putting perigee inside Earth (-1,215 km) so it re-enters on the first orbit.
2. Orbital insertion launch (pitch = 54.0 deg, coast = 160.0 s):
   same unmodified RocketPlant6DOF + StagingController achieves a sustained closed
   Earth orbit (~148.5 km x 6,009 km) and completes 3+ revolutions over 8 hours
   with J2 energy and angular-momentum conservation.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from c_plant_wrapper import CPlant
from controller import FlightPhase, StagingController
from ic_builder import build_eci_ic

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = REPO_ROOT / "build"
RESULTS_DIR = REPO_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

# WGS-84 constants matching modelica/RocketSim/Constants.mo
MU_EARTH = 3.986004418e14
RE_EARTH = 6378137.0
J2_EARTH = 1.08262668e-3


def orbital_elements_j2(r: np.ndarray, v: np.ndarray) -> dict[str, float]:
    """Compute osculating Keplerian elements and exact J2 specific mechanical energy."""
    r = np.asarray(r, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    rmag = float(np.linalg.norm(r))
    vmag = float(np.linalg.norm(v))
    sin_lat = float(r[2]) / rmag

    eps_2body = 0.5 * vmag * vmag - MU_EARTH / rmag
    e_j2 = 0.5 * vmag * vmag - (MU_EARTH / rmag) * (
        1.0 - 0.5 * J2_EARTH * (RE_EARTH / rmag) ** 2 * (3.0 * sin_lat * sin_lat - 1.0)
    )
    a = -MU_EARTH / (2.0 * eps_2body) if abs(eps_2body) > 1e-12 else math.inf
    h_vec = np.cross(r, v)
    h_mag = float(np.linalg.norm(h_vec))
    e_vec = np.cross(v, h_vec) / MU_EARTH - r / rmag
    ecc = float(np.linalg.norm(e_vec))
    rp = a * (1.0 - ecc)
    ra = a * (1.0 + ecc)
    period_s = 2.0 * math.pi * math.sqrt(a**3 / MU_EARTH) if (a > 0.0 and ecc < 1.0) else math.nan
    inc_deg = math.degrees(math.acos(np.clip(h_vec[2] / max(h_mag, 1e-12), -1.0, 1.0)))
    fpa_deg = math.degrees(math.asin(np.clip(float(np.dot(r, v)) / max(rmag * vmag, 1e-12), -1.0, 1.0)))

    return {
        "r_mag_km": rmag / 1e3,
        "alt_km": (rmag - RE_EARTH) / 1e3,
        "v_mag_mps": vmag,
        "eps_2body_j_kg": eps_2body,
        "E_j2_j_kg": e_j2,
        "a_km": a / 1e3,
        "ecc": ecc,
        "h_mag_m2_s": h_mag,
        "hp_km": (rp - RE_EARTH) / 1e3,
        "ha_km": (ra - RE_EARTH) / 1e3,
        "period_s": period_s,
        "inc_deg": inc_deg,
        "fpa_deg": fpa_deg,
    }


def _load_rocket_plant() -> CPlant:
    return CPlant(
        BUILD_DIR / "librocket_plant.so",
        BUILD_DIR / "c_rocket" / "RocketSim_Plant_RocketPlant6DOF_ode.h",
    )


def run_launch_continuation(
    pitch_deg: float = 54.0,
    coast_s: float = 160.0,
    t_end: float = 28800.0,
    stop_on_impact: bool = True,
    qnorm_gain: float = 0.0,
    dt_ascent: float = 0.5,
    dt_orbit: float = 10.0,
    plant: CPlant | None = None,
) -> dict[str, Any]:
    """Simulate two-stage rocket launch through staging and long-horizon orbital flight."""
    if plant is None:
        plant = _load_rocket_plant()

    r0, v0, q0, w0 = build_eci_ic(
        0.0, 0.0, 0.0,
        (0.0, 0.0, -0.32808399),
        (0.0, pitch_deg, 90.0),
        (0.0, 0.0, 0.0),
    )
    m0 = 314000.0
    p_base = plant.make_params(
        dict(
            r_start=r0,
            v_start=v0,
            q_start=q0,
            omega_start=w0,
            m_start=m0,
            k_jet=0.5,
            qnorm_gain=qnorm_gain,
            use_smooth_aero=0.0,
        )
    )
    cmd_slots = {
        k: plant.p_slot(k)
        for k in [
            "stage1_cmd", "stage2_cmd", "staged_cmd",
            "F_ctrl_bx", "F_ctrl_by", "F_ctrl_bz",
            "M_ctrl_bx", "M_ctrl_by", "M_ctrl_bz",
        ]
    }
    ctrl = StagingController(coast_duration_s=coast_s)

    t_cur = 0.0
    x_cur = np.concatenate([r0, v0, q0, w0, [m0]])
    ts_parts: list[np.ndarray] = []
    xs_parts: list[np.ndarray] = []
    phase_parts: list[np.ndarray] = []

    impacted = False
    t_impact: float | None = None
    burnout_state: np.ndarray | None = None

    t_wall0 = time.perf_counter()
    solve_s = 0.0

    while t_cur < t_end - 1e-9:
        phase_now = ctrl.phase
        cmd = ctrl.command(t_cur, x_cur)
        p_phase = ctrl.apply_to_params(p_base, cmd_slots, cmd)

        events: list[Any] = []
        if phase_now != FlightPhase.ORBIT:
            def stage_ev(t: float, x: np.ndarray, _c: StagingController = ctrl) -> float:
                return _c.event_fn(t, x, m_idx=13)

            stage_ev.terminal = True  # type: ignore[attr-defined]
            stage_ev.direction = -1.0  # type: ignore[attr-defined]
            events.append(stage_ev)
            max_step = 0.25
        else:
            if stop_on_impact:
                def impact_ev(t: float, x: np.ndarray) -> float:
                    return float(math.sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) - RE_EARTH)

                impact_ev.terminal = True  # type: ignore[attr-defined]
                impact_ev.direction = -1.0  # type: ignore[attr-defined]
                events.append(impact_ev)
            max_step = np.inf

        ts0 = time.perf_counter()
        sol = solve_ivp(
            lambda t, x, _p=p_phase: plant.rhs(t, x, _p),
            (t_cur, t_end),
            x_cur,
            method="DOP853",
            events=events if events else None,
            dense_output=True,
            rtol=1e-12,
            atol=1e-12,
            max_step=max_step,
        )
        solve_s += time.perf_counter() - ts0
        if not sol.success:
            raise RuntimeError(f"Ascent-to-orbit phase {phase_now} failed: {sol.message}")

        t_hit = float(sol.t[-1])
        dt_step = dt_orbit if phase_now == FlightPhase.ORBIT else dt_ascent
        n_pts = max(2, int(math.ceil((t_hit - t_cur) / dt_step)) + 1)
        t_sel = np.linspace(t_cur, t_hit, n_pts)
        if ts_parts and t_sel[0] <= ts_parts[-1][-1] + 1e-12:
            t_sel = t_sel[1:]
        if t_sel.size > 0:
            ts_parts.append(t_sel)
            xs_parts.append(sol.sol(t_sel).T)
            phase_parts.append(np.full(t_sel.size, int(phase_now), dtype=np.int32))

        x_hit = sol.y[:, -1].copy()
        if phase_now != FlightPhase.ORBIT and sol.t_events and len(sol.t_events[0]) > 0:
            t_cur = float(sol.t_events[0][0])
            x_cur = ctrl.transition(t_cur, x_hit, m_idx=13)
            if ctrl.phase == FlightPhase.ORBIT:
                burnout_state = x_cur.copy()
        elif phase_now == FlightPhase.ORBIT and stop_on_impact and sol.t_events and len(sol.t_events[0]) > 0:
            impacted = True
            t_impact = float(sol.t_events[0][0])
            t_cur = t_impact
            x_cur = x_hit
            break
        else:
            t_cur = t_hit
            x_cur = x_hit

    total_s = time.perf_counter() - t_wall0
    t_all = np.concatenate(ts_parts)
    x_all = np.vstack(xs_parts)
    phases_all = np.concatenate(phase_parts)

    r_all = x_all[:, 0:3]
    v_all = x_all[:, 3:6]
    q_all = x_all[:, 6:10]
    rmag_all = np.linalg.norm(r_all, axis=1)
    vmag_all = np.linalg.norm(v_all, axis=1)
    alt_km_all = (rmag_all - RE_EARTH) / 1e3
    fpa_deg_all = np.degrees(
        np.arcsin(np.clip(np.sum(r_all * v_all, axis=1) / np.maximum(rmag_all * vmag_all, 1e-12), -1.0, 1.0))
    )

    sin_lat_all = r_all[:, 2] / rmag_all
    e_j2_all = 0.5 * vmag_all**2 - (MU_EARTH / rmag_all) * (
        1.0 - 0.5 * J2_EARTH * (RE_EARTH / rmag_all) ** 2 * (3.0 * sin_lat_all**2 - 1.0)
    )
    h_mag_all = np.linalg.norm(np.cross(r_all, v_all), axis=1)
    q_err_all = np.abs(np.linalg.norm(q_all, axis=1) - 1.0)

    orb_mask = phases_all == int(FlightPhase.ORBIT)
    if np.any(orb_mask):
        r_orb = r_all[orb_mask]
        ang = np.unwrap(np.arctan2(r_orb[:, 1], r_orb[:, 0]))
        n_orbits = float((ang[-1] - ang[0]) / (2.0 * math.pi))
        min_orb_alt_km = float(np.min(alt_km_all[orb_mask]))
        max_orb_alt_km = float(np.max(alt_km_all[orb_mask]))
        e_j2_orb = e_j2_all[orb_mask]
        h_orb = h_mag_all[orb_mask]
        e_j2_drift = float(np.max(np.abs(e_j2_orb - e_j2_orb[0])))
        rel_e_j2_drift = e_j2_drift / max(abs(float(e_j2_orb[0])), 1e-12)
        h_drift = float(np.max(np.abs(h_orb - h_orb[0])))
        rel_h_drift = h_drift / max(float(h_orb[0]), 1e-12)
        max_q_err_orb = float(np.max(q_err_all[orb_mask]))
    else:
        n_orbits = 0.0
        min_orb_alt_km = math.nan
        max_orb_alt_km = math.nan
        e_j2_drift = math.nan
        rel_e_j2_drift = math.nan
        h_drift = math.nan
        rel_h_drift = math.nan
        max_q_err_orb = math.nan

    bo_elems = orbital_elements_j2(burnout_state[0:3], burnout_state[3:6]) if burnout_state is not None else {}

    return {
        "pitch_deg": pitch_deg,
        "coast_s": coast_s,
        "t_end_requested_s": t_end,
        "t_end_actual_s": float(t_all[-1]),
        "t_bo1": ctrl.t_bo1,
        "t_stage": ctrl.t_stage,
        "t_bo2": ctrl.t_bo2,
        "impacted": impacted,
        "t_impact": t_impact,
        "n_orbits": n_orbits,
        "min_orb_alt_km": min_orb_alt_km,
        "max_orb_alt_km": max_orb_alt_km,
        "e_j2_drift_j_kg": e_j2_drift,
        "rel_e_j2_drift": rel_e_j2_drift,
        "h_drift_m2_s": h_drift,
        "rel_h_drift": rel_h_drift,
        "max_q_err_orb": max_q_err_orb,
        "burnout_elements": bo_elems,
        "solve_ms": solve_s * 1000.0,
        "total_ms": total_s * 1000.0,
        "solve_rtf": float(t_all[-1]) / max(solve_s, 1e-12),
        "t": t_all,
        "x": x_all,
        "phases": phases_all,
        "alt_km": alt_km_all,
        "v_mps": vmag_all,
        "fpa_deg": fpa_deg_all,
        "E_j2": e_j2_all,
        "h_mag": h_mag_all,
        "q_err": q_err_all,
    }


def write_trajectory_csv(path: Path, res: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        "time_s", "phase",
        "r_eci_x_m", "r_eci_y_m", "r_eci_z_m",
        "v_eci_x_mps", "v_eci_y_mps", "v_eci_z_mps",
        "q_w", "q_x", "q_y", "q_z",
        "omega_bx_rad_s", "omega_by_rad_s", "omega_bz_rad_s",
        "mass_kg", "alt_km", "speed_mps", "fpa_deg", "E_j2_j_kg", "h_mag_m2_s",
    ]
    with path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(headers)
        for i in range(res["t"].size):
            xi = res["x"][i]
            w.writerow([
                f"{res['t'][i]:.6f}",
                int(res["phases"][i]),
                *(f"{val:.9g}" for val in xi),
                f"{res['alt_km'][i]:.6f}",
                f"{res['v_mps'][i]:.6f}",
                f"{res['fpa_deg'][i]:.6f}",
                f"{res['E_j2'][i]:.12g}",
                f"{res['h_mag'][i]:.12g}",
            ])


def make_ascent_to_orbit_plot(nom: dict[str, Any], orb: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    # Panel 1: Equatorial ECI plane (X-Y)
    ax = axes[0, 0]
    th = np.linspace(0.0, 2.0 * math.pi, 360)
    re_km = RE_EARTH / 1e3
    ax.fill(re_km * np.cos(th), re_km * np.sin(th), color="#dbeafe", edgecolor="#1e3a8a", lw=1.2, label="Earth (R_e = 6,378 km)")
    ax.plot(
        nom["x"][:, 0] / 1e3,
        nom["x"][:, 1] / 1e3,
        "--",
        color="#f59e0b",
        lw=1.4,
        label=f"Nominal Case 17 (55.22°, 96.8 s coast → re-entry @ {nom['t_impact']/60:.1f} min)",
    )
    ax.plot(
        orb["x"][:, 0] / 1e3,
        orb["x"][:, 1] / 1e3,
        "-",
        color="#2563eb",
        lw=1.5,
        label=f"Orbital launch ({orb['pitch_deg']:.1f}°, {orb['coast_s']:.0f} s coast → {orb['n_orbits']:.2f} orbits)",
    )
    ax.scatter([orb["x"][0, 0] / 1e3], [orb["x"][0, 1] / 1e3], color="#ef4444", s=28, zorder=5, label="Launch site (0°N, 0°E)")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("ECI X [km]")
    ax.set_ylabel("ECI Y [km]")
    ax.set_title("Equatorial ECI Trajectory (Launch to Orbit)")
    ax.legend(loc="lower left", fontsize=7.5)

    # Panel 2: Altitude vs Time over 8 h
    ax = axes[0, 1]
    ax.plot(nom["t"] / 3600.0, nom["alt_km"], "--", color="#f59e0b", lw=1.4, label=f"Nominal Case 17 (apogee {np.max(nom['alt_km']):.0f} km, impacts)")
    ax.plot(
        orb["t"] / 3600.0,
        orb["alt_km"],
        "-",
        color="#2563eb",
        lw=1.5,
        label=f"Orbital launch (perigee {orb['min_orb_alt_km']:.1f} km, apogee {orb['max_orb_alt_km']:.0f} km)",
    )
    ax.axhline(100.0, color="#10b981", ls=":", lw=1.1, label="Kármán line (100 km)")
    ax.axhline(0.0, color="#ef4444", ls=":", lw=1.0)
    ax.set_xlabel("Time [hr]")
    ax.set_ylabel("Altitude above R_e [km]")
    ax.set_title("8-Hour Altitude History (3+ Complete Orbits)")
    ax.legend(loc="upper right", fontsize=7.5)

    # Panel 3: Ascent phase speed & flight-path angle (0..320 s)
    ax = axes[1, 0]
    m_nom = nom["t"] <= 320.0
    m_orb = orb["t"] <= 320.0
    l1 = ax.plot(nom["t"][m_nom], nom["v_mps"][m_nom] / 1e3, "--", color="#f59e0b", lw=1.4, label="Speed — Nominal Case 17 [km/s]")
    l2 = ax.plot(orb["t"][m_orb], orb["v_mps"][m_orb] / 1e3, "-", color="#2563eb", lw=1.6, label="Speed — Orbital launch [km/s]")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("ECI Speed [km/s]")
    ax.set_title("Ascent Profile: Speed & Flight-Path Angle (0–320 s)")
    ax2 = ax.twinx()
    ax2.grid(False)
    l3 = ax2.plot(nom["t"][m_nom], nom["fpa_deg"][m_nom], ":", color="#b45309", lw=1.3, label="FPA — Nominal Case 17 [deg]")
    l4 = ax2.plot(orb["t"][m_orb], orb["fpa_deg"][m_orb], "-.", color="#10b981", lw=1.3, label="FPA — Orbital launch [deg]")
    ax2.set_ylabel("Flight-Path Angle [deg]")
    ax.axvline(orb["t_bo1"], color="#64748b", ls=":", lw=0.8, alpha=0.6)
    ax.axvline(orb["t_stage"], color="#64748b", ls=":", lw=0.8, alpha=0.6)
    ax.axvline(orb["t_bo2"], color="#64748b", ls=":", lw=0.8, alpha=0.6)
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [ln.get_label() for ln in lines], loc="center right", fontsize=7.2)

    # Panel 4: Long-horizon conservation diagnostics in orbital phase
    ax = axes[1, 1]
    om = orb["phases"] == int(FlightPhase.ORBIT)
    t_orb_hr = orb["t"][om] / 3600.0
    e_rel = np.maximum(np.abs(orb["E_j2"][om] - orb["E_j2"][om][0]) / abs(orb["E_j2"][om][0]), 1e-16)
    h_rel = np.maximum(np.abs(orb["h_mag"][om] - orb["h_mag"][om][0]) / orb["h_mag"][om][0], 1e-16)
    q_err = np.maximum(orb["q_err"][om], 1e-16)
    ax.semilogy(t_orb_hr, e_rel, color="#2563eb", lw=1.3, label=f"Rel J2 Energy Drift (max {orb['rel_e_j2_drift']:.2e})")
    ax.semilogy(t_orb_hr, h_rel, color="#10b981", lw=1.3, label=f"Rel |h| Drift (max {orb['rel_h_drift']:.2e})")
    ax.semilogy(t_orb_hr, q_err, color="#ef4444", lw=1.2, label=f"Quaternion |‖q‖−1| (max {orb['max_q_err_orb']:.2e})")
    ax.set_xlabel("Time [hr]")
    ax.set_ylabel("Relative Drift / Norm Error")
    ax.set_title("8-Hour Orbital Conservation & Attitude Stability (RocketPlant6DOF)")
    ax.legend(loc="lower right", fontsize=7.5)

    fig.suptitle(
        "Two-Stage Rocket Launch-to-Orbit Verification (Unmodified 14-State RocketPlant6DOF)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run two-stage rocket ascent-to-orbit continuation simulation.")
    parser.add_argument("--pitch-deg", type=float, default=54.0, help="Orbital launch initial pitch [deg].")
    parser.add_argument("--coast-s", type=float, default=160.0, help="Orbital launch S1-to-S2 coast duration [s].")
    parser.add_argument("--t-end", type=float, default=28800.0, help="Total simulation horizon [s] (default 8 h).")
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
    args = parser.parse_args()

    plant = _load_rocket_plant()
    nom = run_launch_continuation(pitch_deg=55.22, coast_s=96.79, t_end=args.t_end, stop_on_impact=True, plant=plant)
    orb = run_launch_continuation(
        pitch_deg=args.pitch_deg, coast_s=args.coast_s, t_end=args.t_end, stop_on_impact=True, plant=plant
    )
    write_trajectory_csv(args.csv, orb)
    make_ascent_to_orbit_plot(nom, orb, args.plot)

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
        f"  Orbital Launch  ({orb['pitch_deg']:.2f} deg, {orb['coast_s']:.2f} s coast): "
        f"t_bo1={orb['t_bo1']:.3f} s, t_stage={orb['t_stage']:.3f} s, t_bo2={orb['t_bo2']:.3f} s"
    )
    print(
        f"    Burnout orbit: alt={bo_orb['alt_km']:.1f} km, v={bo_orb['v_mag_mps']:.1f} m/s, "
        f"fpa={bo_orb['fpa_deg']:.2f} deg, a={bo_orb['a_km']:.1f} km, e={bo_orb['ecc']:.4f}, "
        f"T={bo_orb['period_s']/60:.2f} min"
    )
    print(
        f"    8 h propagation ({orb['n_orbits']:.2f} orbits, impacted={orb['impacted']}): "
        f"alt=[{orb['min_orb_alt_km']:.2f}, {orb['max_orb_alt_km']:.2f}] km, "
        f"rel_E_J2={orb['rel_e_j2_drift']:.2e}, rel_|h|={orb['rel_h_drift']:.2e}, "
        f"max_|q-1|={orb['max_q_err_orb']:.2e}"
    )
    print(
        f"    Solve time: {orb['solve_ms']:.1f} ms ({orb['solve_rtf']:.0f}x RT) "
        f"-> {args.csv.relative_to(REPO_ROOT)}, {args.plot.relative_to(REPO_ROOT)}"
    )


if __name__ == "__main__":
    main()
