"""Plotting routines for two-stage rocket ascent-to-orbit and closed-loop GNC diagnostics."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from controller.staging import FlightPhase
from sim.py.ic_builder import RE_WGS84


def make_ascent_to_orbit_plot(
    nom: dict[str, Any],
    orb: dict[str, Any],
    out_path: Path,
    closed_loop: dict[str, Any] | None = None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))

    # Panel 1: Equatorial ECI plane (X-Y)
    ax = axes[0, 0]
    th = np.linspace(0.0, 2.0 * math.pi, 360)
    re_km = RE_WGS84 / 1e3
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
        label=f"Open-loop orbital ({orb['pitch_deg']:.1f}°, {orb['coast_s']:.0f} s coast → e={orb['burnout_elements']['ecc']:.3f})",
    )
    if closed_loop is not None:
        bo_cl = closed_loop["burnout_elements"]
        ax.plot(
            closed_loop["x"][:, 0] / 1e3,
            closed_loop["x"][:, 1] / 1e3,
            "-",
            color="#059669",
            lw=1.7,
            label=(
                f"Closed-loop {closed_loop['nav_filter'].upper()} + TVC "
                f"(e={bo_cl['ecc']:.4f}, {closed_loop['n_orbits']:.2f} orbits)"
            ),
        )
    ax.scatter([orb["x"][0, 0] / 1e3], [orb["x"][0, 1] / 1e3], color="#ef4444", s=28, zorder=5, label="Launch site (0°N, 0°E)")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("ECI X [km]")
    ax.set_ylabel("ECI Y [km]")
    ax.set_title("Equatorial ECI Trajectory (Launch to Orbit)")
    ax.legend(loc="lower left", fontsize=7.0)

    # Panel 2: Altitude vs Time over 8 h
    ax = axes[0, 1]
    ax.plot(nom["t"] / 3600.0, nom["alt_km"], "--", color="#f59e0b", lw=1.4, label=f"Nominal Case 17 (apogee {np.max(nom['alt_km']):.0f} km, impacts)")
    ax.plot(
        orb["t"] / 3600.0,
        orb["alt_km"],
        "-",
        color="#2563eb",
        lw=1.5,
        label=f"Open-loop orbital ({orb['min_orb_alt_km']:.0f} × {orb['max_orb_alt_km']:.0f} km)",
    )
    if closed_loop is not None:
        ax.plot(
            closed_loop["t"] / 3600.0,
            closed_loop["alt_km"],
            "-",
            color="#059669",
            lw=1.7,
            label=f"Closed-loop {closed_loop['nav_filter'].upper()} ({closed_loop['min_orb_alt_km']:.0f} × {closed_loop['max_orb_alt_km']:.0f} km)",
        )
    ax.axhline(100.0, color="#10b981", ls=":", lw=1.1, label="Kármán line (100 km)")
    ax.axhline(0.0, color="#ef4444", ls=":", lw=1.0)
    ax.set_xlabel("Time [hr]")
    ax.set_ylabel("Altitude above R_e [km]")
    ax.set_title("8-Hour Altitude History")
    ax.legend(loc="upper right", fontsize=7.0)

    # Panel 3: Ascent phase speed & flight-path angle (0..380 s)
    ax = axes[1, 0]
    t_lim = 380.0
    m_nom = nom["t"] <= t_lim
    m_orb = orb["t"] <= t_lim
    l1 = ax.plot(nom["t"][m_nom], nom["v_mps"][m_nom] / 1e3, "--", color="#f59e0b", lw=1.3, label="Speed — Nominal Case 17")
    l2 = ax.plot(orb["t"][m_orb], orb["v_mps"][m_orb] / 1e3, "-", color="#2563eb", lw=1.5, label="Speed — Open-loop")
    lines = l1 + l2
    if closed_loop is not None:
        m_cl = closed_loop["t"] <= t_lim
        lines += ax.plot(
            closed_loop["t"][m_cl],
            closed_loop["v_mps"][m_cl] / 1e3,
            "-",
            color="#059669",
            lw=1.6,
            label=f"Speed — Closed-loop {closed_loop['nav_filter'].upper()}",
        )
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("ECI Speed [km/s]")
    ax.set_title("Ascent Profile: Speed & Flight-Path Angle")
    ax2 = ax.twinx()
    ax2.grid(False)
    lines += ax2.plot(orb["t"][m_orb], orb["fpa_deg"][m_orb], ":", color="#2563eb", lw=1.2, label="FPA — Open-loop [deg]")
    if closed_loop is not None:
        m_cl = closed_loop["t"] <= t_lim
        lines += ax2.plot(
            closed_loop["t"][m_cl],
            closed_loop["fpa_deg"][m_cl],
            "-.",
            color="#059669",
            lw=1.2,
            label="FPA — Closed-loop [deg]",
        )
    ax2.set_ylabel("Flight-Path Angle [deg]")
    ax.legend(lines, [ln.get_label() for ln in lines], loc="center right", fontsize=6.8)

    # Panel 4: Long-horizon conservation diagnostics in orbital phase
    ax = axes[1, 1]
    ref = closed_loop if closed_loop is not None else orb
    om = ref["phases"] == FlightPhase.ORBIT.value
    t_orb_hr = ref["t"][om] / 3600.0
    e_rel = np.maximum(np.abs(ref["E_j2"][om] - ref["E_j2"][om][0]) / abs(ref["E_j2"][om][0]), 1e-16)
    h_rel = np.maximum(np.abs(ref["h_mag"][om] - ref["h_mag"][om][0]) / ref["h_mag"][om][0], 1e-16)
    q_err = np.maximum(ref["q_err"][om], 1e-16)
    ax.semilogy(t_orb_hr, e_rel, color="#2563eb", lw=1.3, label=f"Rel J2 Energy Drift (max {ref['rel_e_j2_drift']:.2e})")
    ax.semilogy(t_orb_hr, h_rel, color="#10b981", lw=1.3, label=f"Rel |h| Drift (max {ref['rel_h_drift']:.2e})")
    ax.semilogy(t_orb_hr, q_err, color="#ef4444", lw=1.2, label=f"Quaternion |‖q‖−1| (max {ref['max_q_err_orb']:.2e})")
    ax.set_xlabel("Time [hr]")
    ax.set_ylabel("Relative Drift / Norm Error")
    ref_title = f"Closed-Loop {ref['nav_filter'].upper()}" if closed_loop is not None else "Open-Loop"
    ax.set_title(f"8-Hour Orbital Conservation ({ref_title})")
    ax.legend(loc="lower right", fontsize=7.5)

    fig.suptitle(
        "Two-Stage Rocket Launch-to-Orbit Verification (Unmodified 14-State RocketPlant6DOF)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def make_gnc_diagnostics_plot(gnc_runs: list[dict[str, Any]], out_path: Path) -> None:
    """Create 2x3 closed-loop GNC diagnostics figure (TVC, aero, GEMS, MEKF/UKF nav errors)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8.5, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6))
    primary = gnc_runs[0]
    t = primary["t_asc"]

    # (0, 0) TVC gimbal pitch & yaw cmd vs achieved
    ax = axes[0, 0]
    ax.plot(t, primary["delta_cmd_deg"][:, 0], "--", color="#93c5fd", lw=1.0, label="Pitch cmd δy")
    ax.plot(t, primary["delta_act_deg"][:, 0], "-", color="#2563eb", lw=1.2, label="Pitch act δy")
    ax.plot(t, primary["delta_cmd_deg"][:, 1], "--", color="#fca5a5", lw=1.0, label="Yaw cmd δz")
    ax.plot(t, primary["delta_act_deg"][:, 1], "-", color="#dc2626", lw=1.2, label="Yaw act δz")
    ax.axhline(15.0, color="#111827", ls=":", lw=0.9, label="±15° gimbal limit")
    ax.axhline(-15.0, color="#111827", ls=":", lw=0.9)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Gimbal Angle [deg]")
    ax.set_title(f"TVC Actuator Response ({primary['nav_filter'].upper()}, 5 Hz LPF)")
    ax.legend(loc="best", fontsize=6.8)

    # (0, 1) Dynamic pressure & AoA (Stage 1)
    ax = axes[0, 1]
    s1_mask = t <= (primary["t_bo1"] + 5.0 if primary["t_bo1"] else 50.0)
    l1 = ax.plot(t[s1_mask], primary["qbar_kpa"][s1_mask], "-", color="#0284c7", lw=1.4, label="Dynamic pressure [kPa]")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Dynamic Pressure [kPa]")
    ax.set_title(f"Stage 1 Loads (max q̄={primary['max_qbar_kpa']:.1f} kPa, max |α|={primary['max_aoa_deg']:.1f}°)")
    ax2 = ax.twinx()
    ax2.grid(False)
    l2 = ax2.plot(t[s1_mask], primary["aoa_deg"][s1_mask], "-", color="#ea580c", lw=1.2, label="AoA α [deg]")
    ax2.set_ylabel("Angle of Attack [deg]")
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=7.0)

    # (0, 2) S2 GEMS yaw weave & flight-path angle
    ax = axes[0, 2]
    s2_start = (primary["t_stage"] - 5.0) if primary["t_stage"] else 0.0
    s2_mask = t >= s2_start
    l1 = ax.plot(t[s2_mask], primary["gems_deg"][s2_mask], "-", color="#7c3aed", lw=1.4, label="GEMS yaw weave ψ [deg]")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Yaw Weave [deg]")
    ax.set_title("Stage 2 PEG + GEMS Energy Management")
    ax2 = ax.twinx()
    ax2.grid(False)
    l2 = ax2.plot(t[s2_mask], primary["fpa_deg"][: t.size][s2_mask], "--", color="#059669", lw=1.2, label="FPA [deg]")
    ax2.set_ylabel("Flight-Path Angle [deg]")
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], loc="best", fontsize=7.0)

    colors = {"mekf": "#2563eb", "ukf": "#dc2626"}
    styles = {"mekf": "-", "ukf": "--"}
    # (1, 0) Nav Position error + 3-sigma
    ax = axes[1, 0]
    for run in gnc_runs:
        c = colors.get(run["nav_filter"], "#111827")
        ls = styles.get(run["nav_filter"], "-")
        lbl = run["nav_filter"].upper()
        err_m = np.linalg.norm(run["nav_err"][:, 0:3], axis=1)
        sig3_m = 3.0 * np.linalg.norm(run["nav_sig"][:, 0:3], axis=1)
        ax.plot(run["t_asc"], err_m, ls=ls, color=c, lw=1.4 if ls == "-" else 1.2, label=f"{lbl} ‖δr‖ (RMSE {run['nav_pos_rmse_m']:.2f} m)")
        ax.plot(run["t_asc"], sig3_m, ":", color=c, lw=1.0, alpha=0.8, label=f"{lbl} 3σ")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Position Error [m]")
    ax.set_title("INS Position Error vs ±3σ (LN-200S + TR-2S)")
    ax.legend(loc="best", fontsize=6.8)

    # (1, 1) Nav Velocity error + 3-sigma
    ax = axes[1, 1]
    for run in gnc_runs:
        c = colors.get(run["nav_filter"], "#111827")
        ls = styles.get(run["nav_filter"], "-")
        lbl = run["nav_filter"].upper()
        err_v = np.linalg.norm(run["nav_err"][:, 3:6], axis=1)
        sig3_v = 3.0 * np.linalg.norm(run["nav_sig"][:, 3:6], axis=1)
        ax.plot(run["t_asc"], err_v, ls=ls, color=c, lw=1.4 if ls == "-" else 1.2, label=f"{lbl} ‖δv‖ (RMSE {run['nav_vel_rmse_mps']:.3f} m/s)")
        ax.plot(run["t_asc"], sig3_v, ":", color=c, lw=1.0, alpha=0.8, label=f"{lbl} 3σ")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Velocity Error [m/s]")
    ax.set_title("INS Velocity Error vs ±3σ")
    ax.legend(loc="best", fontsize=6.8)

    # (1, 2) Nav Attitude error + 3-sigma
    ax = axes[1, 2]
    for run in gnc_runs:
        c = colors.get(run["nav_filter"], "#111827")
        ls = styles.get(run["nav_filter"], "-")
        lbl = run["nav_filter"].upper()
        err_a = np.degrees(np.linalg.norm(run["nav_err"][:, 6:9], axis=1))
        sig3_a = np.degrees(3.0 * np.linalg.norm(run["nav_sig"][:, 6:9], axis=1))
        ax.plot(run["t_asc"], err_a, ls=ls, color=c, lw=1.4 if ls == "-" else 1.2, label=f"{lbl} ‖δθ‖ (RMSE {run['nav_att_rmse_deg']:.3f}°)")
        ax.plot(run["t_asc"], sig3_a, ":", color=c, lw=1.0, alpha=0.8, label=f"{lbl} 3σ")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Attitude Error [deg]")
    ax.set_title("INS Attitude Error vs ±3σ")
    ax.legend(loc="best", fontsize=6.8)

    fig.suptitle(
        "Closed-Loop GNC Diagnostics: 5 Hz / ±15° TVC, LN-200S IMU, TR-2S LEO GPS (Rumoca StrapdownINS)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def make_tvc_command_plot(gnc_runs: list[dict[str, Any]], out_path: Path) -> None:
    """Create 2x2 TVC command & actuator response figure (Stage 1, Stage 2, cone angle, lag)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8.5, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
    primary = gnc_runs[0]
    t = primary["t_asc"]
    cmd = primary["delta_cmd_deg"]
    act = primary["delta_act_deg"]
    t_bo1 = primary["t_bo1"] if primary["t_bo1"] is not None else 40.0
    t_stage = primary["t_stage"] if primary["t_stage"] is not None else t[-1]
    t_bo2 = primary["t_bo2"] if primary["t_bo2"] is not None else t[-1]

    def _plot_axes_pair(ax: Any, mask: np.ndarray, title: str) -> None:
        if not np.any(mask):
            ax.set_title(f"{title} (no data)")
            return
        ax.plot(t[mask], cmd[mask, 0], "--", color="#93c5fd", lw=1.2, label="Pitch cmd δy")
        ax.plot(t[mask], act[mask, 0], "-", color="#2563eb", lw=1.4, label="Pitch act δy")
        ax.plot(t[mask], cmd[mask, 1], "--", color="#fca5a5", lw=1.2, label="Yaw cmd δz")
        ax.plot(t[mask], act[mask, 1], "-", color="#dc2626", lw=1.4, label="Yaw act δz")
        ax.axhline(15.0, color="#111827", ls=":", lw=0.9, label="±15° limit")
        ax.axhline(-15.0, color="#111827", ls=":", lw=0.9)
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Gimbal Angle [deg]")
        ax.set_title(title)
        ax.legend(loc="best", fontsize=7.0)

    # (0, 0) Stage 1 burn zoomed
    _plot_axes_pair(
        axes[0, 0],
        t <= t_bo1 + 1.0,
        f"Stage 1 Burn TVC ({primary['nav_filter'].upper()}: 0 → {t_bo1:.1f} s)",
    )

    # (0, 1) Stage 2 burn zoomed
    _plot_axes_pair(
        axes[0, 1],
        (t >= t_stage - 1.0) & (t <= t_bo2 + 1.0),
        f"Stage 2 Burn TVC ({primary['nav_filter'].upper()}: {t_stage:.1f} → {t_bo2:.1f} s)",
    )

    # (1, 0) Total cone deflection magnitude across all active filters
    ax = axes[1, 0]
    colors = {"mekf": "#2563eb", "ukf": "#dc2626"}
    styles = {"mekf": "-", "ukf": "--"}
    for run in gnc_runs:
        lbl = run["nav_filter"].upper()
        c = colors.get(run["nav_filter"], "#111827")
        ls = styles.get(run["nav_filter"], "-")
        cone_cmd = np.linalg.norm(run["delta_cmd_deg"], axis=1)
        cone_act = np.linalg.norm(run["delta_act_deg"], axis=1)
        ax.plot(run["t_asc"], cone_cmd, ":", color=c, lw=1.0, alpha=0.8, label=f"{lbl} cmd ‖δ‖")
        ax.plot(run["t_asc"], cone_act, ls=ls, color=c, lw=1.4 if ls == "-" else 1.2, label=f"{lbl} act ‖δ‖ (peak {run['max_tvc_deg']:.2f}°)")
    ax.axhline(15.0, color="#111827", ls=":", lw=0.9, label="15° cone limit")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Cone Deflection ‖δ‖ [deg]")
    ax.set_title("Total TVC Cone Angle (Full Ascent)")
    ax.legend(loc="best", fontsize=7.0)

    # (1, 1) Tracking error (cmd - act) showing 5 Hz actuator lag
    ax = axes[1, 1]
    err_y = cmd[:, 0] - act[:, 0]
    err_z = cmd[:, 1] - act[:, 1]
    ax.plot(t, err_y, "-", color="#2563eb", lw=1.1, label="Pitch lag (δy_cmd − δy_act)")
    ax.plot(t, err_z, "-", color="#dc2626", lw=1.1, alpha=0.9, label="Yaw lag (δz_cmd − δz_act)")
    ax.axhline(0.0, color="#111827", ls=":", lw=0.8)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Tracking Error [deg]")
    ax.set_title(f"5 Hz TVC Actuator Lag ({primary['nav_filter'].upper()})")
    ax.legend(loc="best", fontsize=7.0)

    fig.suptitle(
        "Closed-Loop TVC Commands & 5 Hz / ±15° Actuator Response",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def make_flex_slosh_plot(runs: list[dict[str, Any]], out_path: Path) -> None:
    """Plot throttle/axial-g, LOX/RP-1 slosh, flexible tip deflection, and modal frequencies."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

    primary = runs[0]
    t = primary["t_asc"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.0))

    # (0, 0) Throttle & Axial g-load
    ax = axes[0, 0]
    ax.plot(t, primary["throttle_cmd"], "--", color="#64748b", lw=1.1, label="Throttle cmd")
    ax.plot(t, primary["throttle_eff"], "-", color="#2563eb", lw=1.4, label="Throttle eff")
    ax.set_ylabel("Throttle Fraction [-]", color="#2563eb")
    ax.set_ylim(-0.05, 1.15)
    ax2 = ax.twinx()
    ax2.plot(t, primary["ax_g"], "-", color="#dc2626", lw=1.2, alpha=0.85, label=f"Axial g (peak {primary['max_ax_g']:.2f} g)")
    ax2.axhline(4.5, color="#dc2626", ls=":", lw=0.9, alpha=0.6)
    ax2.set_ylabel("Axial Acceleration [g]", color="#dc2626")
    ax.set_xlabel("Time [s]")
    ax.set_title("Throttle Bucket & 4.5 g Axial Load Limiter")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=7.5)

    # (0, 1) LOX & RP-1 slosh displacement magnitude
    ax = axes[0, 1]
    sl_lox = np.hypot(primary["slosh_qy"][:, 0], primary["slosh_qz"][:, 0])
    sl_rp1 = np.hypot(primary["slosh_qy"][:, 1], primary["slosh_qz"][:, 1])
    ax.plot(t, sl_lox * 1e3, "-", color="#0284c7", lw=1.3, label=f"LOX ‖q‖ (peak {np.max(sl_lox)*1e3:.1f} mm)")
    ax.plot(t, sl_rp1 * 1e3, "-", color="#d97706", lw=1.3, alpha=0.9, label=f"RP-1 ‖q‖ (peak {np.max(sl_rp1)*1e3:.1f} mm)")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Slosh Displacement [mm]")
    ax.set_title("LOX / RP-1 1st-Mode Slosh Displacement")
    ax.legend(loc="best", fontsize=7.5)

    # (1, 0) Nose-tip bending deflection (compare notch vs unnotched if multiple runs provided)
    ax = axes[1, 0]
    palette = ["#2563eb", "#dc2626", "#16a34a", "#9333ea"]
    for i, run in enumerate(runs):
        w_tip = np.hypot(run["flex_w_nose"][:, 0], run["flex_w_nose"][:, 1]) * 1e3
        lbl = f"{run['nav_filter'].upper()} (notch={'on' if run['notch_enabled'] else 'off'}, peak {np.max(w_tip):.2f} mm)"
        ax.plot(run["t_asc"], w_tip, color=palette[i % len(palette)], lw=1.2, alpha=0.9, label=lbl)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Nose-Tip Deflection [mm]")
    ax.set_title("Flexible Body Nose-Tip Deflection")
    ax.legend(loc="best", fontsize=7.5)

    # (1, 1) Mass-scheduled slosh & flex modal frequencies
    ax = axes[1, 1]
    ax.plot(t, primary["flex_f_hz"][:, 0], "-", color="#7c3aed", lw=1.4, label="Flex Mode 1 [Hz]")
    ax.plot(t, primary["flex_f_hz"][:, 1], "--", color="#4f46e5", lw=1.2, label="Flex Mode 2 [Hz]")
    ax.plot(t, primary["slosh_f_hz"][:, 0], "-", color="#0284c7", lw=1.2, label="Slosh LOX [Hz]")
    ax.plot(t, primary["slosh_f_hz"][:, 1], ":", color="#d97706", lw=1.3, label="Slosh RP-1 [Hz]")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Natural Frequency [Hz]")
    ax.set_title("Mass- & Acceleration-Scheduled Modal Frequencies")
    ax.legend(loc="best", fontsize=7.5)

    fig.suptitle(
        "TwoStageLV-Class LOX/RP-1 42-State Throttle, Slosh & Flexible Bending Diagnostics",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
