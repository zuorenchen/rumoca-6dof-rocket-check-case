"""Summary plotting routines for NESC passive, Case 17, and orbital check-cases."""

from __future__ import annotations

from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from validation.nesc.metrics import PLOTS_DIR, interp_series


def make_plots(passive_res: list[dict[str, Any]], c17: dict[str, Any]) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

    # 1. Case 17 Overview
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)
    s4, s5, s6, op, oc = c17["sim04"], c17["sim05"], c17["sim06"], c17["ours_py"], c17["ours_c"]
    panels = [
        (axes[0, 0], "altitudeMsl_ft", "Altitude MSL [ft]", 1.0),
        (axes[0, 1], "longitude_deg", "Geodetic Longitude [deg]", 1.0),
        (axes[1, 0], "eulerAngle_deg_Pitch", "Pitch Angle [deg]", 1.0),
        (axes[1, 1], "bodyAngularRateWrtEi_deg_s_Pitch", "Pitch Rate wrt ECI [deg/s]", 1.0),
        (axes[2, 0], "dynamicPressure_lbf_ft2", "Dynamic Pressure [lbf/ft²]", 1.0),
        (axes[2, 1], "aero_bodyMoment_ftlbf_M", "Aero Pitch Moment (CM) [ft·lbf]", 1.0),
    ]
    for ax, col, ylabel, scale in panels:
        ax.plot(s6["time"], s6[col] * scale, ":", color="#94a3b8", lw=1.2, label="NESC SIM 06")
        ax.plot(s5["time"], s5[col] * scale, "--", color="#f59e0b", lw=1.2, label="NESC SIM 05 (1 kHz)")
        ax.plot(s4["time"], s4[col] * scale, "-", color="#1e293b", lw=2.0, label="NESC SIM 04 (events)")
        ax.plot(op["time"], op[col] * scale, "--", color="#2563eb", lw=1.4, label="Rumoca c-ode (Python)")
        ax.plot(oc["time"], oc[col] * scale, ":", color="#10b981", lw=1.2, label="Rumoca c-ode (C99)")
        ax.set_ylabel(ylabel)
        for tev in (37.38, 134.17, 195.36):
            ax.axvline(tev, color="#64748b", ls=":", lw=0.7, alpha=0.6)
    axes[2, 0].set_xlabel("Time [s]")
    axes[2, 1].set_xlabel("Time [s]")
    axes[0, 0].legend(loc="upper left", fontsize=7.5)
    fig.suptitle("NESC Atmospheric Check-case 17: Rumoca 14-State Rocket vs Reference Ensemble", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "case17_overview.png", dpi=150)
    plt.close(fig)

    # 2. Case 17 Residuals vs SIM 04
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
    t = c17["t"]
    ax = axes[0, 0]
    ax.plot(t, c17["dr_05_04"], color="#f59e0b", lw=1.5, label=f"SIM 05 − SIM 04 (end {c17['dr_05_04'][-1]:.2f} ft)")
    ax.plot(t, c17["dr_py_04"], color="#2563eb", lw=1.5, label=f"Rumoca (Py) − SIM 04 (end {c17['dr_py_04'][-1]:.2f} ft)")
    ax.plot(t, c17["dr_c_04"], "--", color="#10b981", lw=1.2, label=f"Rumoca (C99) − SIM 04 (end {c17['dr_c_04'][-1]:.2f} ft)")
    ax.axhline(22.0, color="#ef4444", ls="--", lw=1.0, label="Target band (22 ft)")
    ax.set_ylabel("3D ECI Position Diff [ft]")
    ax.legend(fontsize=7.5)

    for ax, col, ylabel in [
        (axes[0, 1], "altitudeMsl_ft", "Altitude Residual [ft]"),
        (axes[1, 0], "eulerAngle_deg_Pitch", "Pitch Residual [deg]"),
        (axes[1, 1], "bodyAngularRateWrtEi_deg_s_Pitch", "Pitch-Rate Residual [deg/s]"),
    ]:
        d05 = s4[col] - interp_series(t, s5["time"], s5[col])
        dpy = s4[col] - interp_series(t, op["time"], op[col])
        dc = s4[col] - interp_series(t, oc["time"], oc[col])
        ax.plot(t, d05, color="#f59e0b", lw=1.3, label="SIM 04 − SIM 05")
        ax.plot(t, dpy, color="#2563eb", lw=1.3, label="SIM 04 − Rumoca (Py)")
        ax.plot(t, dc, "--", color="#10b981", lw=1.1, label="SIM 04 − Rumoca (C99)")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=7.5)
    axes[1, 0].set_xlabel("Time [s]")
    axes[1, 1].set_xlabel("Time [s]")
    fig.suptitle("NESC Case 17 Residuals Relative to SIM 04 (Exact-Event Primary Reference)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "case17_residuals_vs_sim04.png", dpi=150)
    plt.close(fig)

    # 3. Passive Cases 2x3 Grid
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    specs = [
        ("Atmos_01", "altitudeMsl_ft", "Altitude MSL [ft]", "Case 1: Dropped Sphere (Dragless)"),
        ("Atmos_02", "bodyAngularRateWrtEi_deg_s_Pitch", "Pitch Rate wrt ECI [deg/s]", "Case 2: Tumbling Brick (No Damping)"),
        ("Atmos_03", "bodyAngularRateWrtEi_deg_s_Pitch", "Pitch Rate wrt ECI [deg/s]", "Case 3: Tumbling Brick (Damped)"),
        ("Atmos_04", "altitudeMsl_ft", "Altitude MSL [ft]", "Case 4: Sphere Drop (Round, Non-Rot)"),
        ("Atmos_05", "altitudeMsl_ft", "Altitude MSL [ft]", "Case 5: Sphere Drop (Round, Rot)"),
        ("Atmos_09", "longitude_deg", "Geodetic Longitude [deg]", "Case 9: Eastward Cannonball"),
    ]
    rmap = {r["case"]: r for r in passive_res}
    for ax, (cid, col, ylabel, title) in zip(axes.flat, specs):
        entry = rmap[cid]
        for s in entry["sims"]:
            ax.plot(s["ref"]["time"], s["ref"][col], color="#94a3b8", lw=0.9, alpha=0.7)
        ax.plot(entry["ours"]["time"], entry["ours"][col], "--", color="#2563eb", lw=1.6, label="Rumoca 13-state")
        med_err = float(np.median([s["final_pos_err_ft"] for s in entry["sims"]]))
        min_err = float(np.min([s["final_pos_err_ft"] for s in entry["sims"]]))
        ax.set_title(f"{title}\n(min/med final Δr vs ensemble: {min_err:.3f} / {med_err:.3f} ft)", fontsize=9.5)
        ax.set_xlabel("Time [s]")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=7.5)
    fig.suptitle("Passive 13-State Stepping-Stone Validation vs NESC Ensemble", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "passive_cases_validation.png", dpi=150)
    plt.close(fig)


def make_orbital_plot(orb_res: list[dict[str, Any]]) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    omap = {r["case"]: r for r in orb_res}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    # Panel 1: ECI position difference vs SIM B for pure-gravity/3rd-body cases
    ax = axes[0, 0]
    for cid, color in [("Orbit_02", "#1e293b"), ("Orbit_03A", "#2563eb"), ("Orbit_03B", "#10b981"), ("Orbit_04", "#f59e0b")]:
        entry = omap[cid]
        sB = next(s for s in entry["sims"] if s["sim"].endswith("sim_B"))
        t = sB["ref"]["time"] / 3600.0
        dr = np.sqrt(
            (sB["ref"]["eiPosition_m_X"] - interp_series(sB["ref"]["time"], entry["ours"]["time"], entry["ours"]["eiPosition_m_X"])) ** 2
            + (sB["ref"]["eiPosition_m_Y"] - interp_series(sB["ref"]["time"], entry["ours"]["time"], entry["ours"]["eiPosition_m_Y"])) ** 2
            + (sB["ref"]["eiPosition_m_Z"] - interp_series(sB["ref"]["time"], entry["ours"]["time"], entry["ours"]["eiPosition_m_Z"])) ** 2
        )
        ax.plot(t, dr, color=color, lw=1.4, label=f"{cid} (end {dr[-1]:.2f} m)")
    ax.set_title("2-Body, 4×4, 8×8 & 3rd-Body ECI Error vs SIM B")
    ax.set_xlabel("Time [hr]")
    ax.set_ylabel("3D ECI Pos Diff [m]")
    ax.legend(fontsize=7.5)

    # Panel 2: MET thermospheric density for 05A/B/C
    ax = axes[0, 1]
    for cid, color, lbl in [("Orbit_05A", "#2563eb", "05A (Min)"), ("Orbit_05B", "#10b981", "05B (Mean)"), ("Orbit_05C", "#ef4444", "05C (Max)")]:
        entry = omap[cid]
        sB = next(s for s in entry["sims"] if s["sim"].endswith("sim_B"))
        ax.semilogy(sB["ref"]["time"] / 3600.0, sB["ref"]["airDensity_kg_m3"], color=color, lw=1.0, alpha=0.55)
        ax.semilogy(entry["ours"]["time"] / 3600.0, entry["ours"]["airDensity_kg_m3"], "--", color=color, lw=1.4, label=f"{lbl} (Rumoca MET)")
    ax.set_title("MET Thermospheric Density vs SIM B (05A/B/C)")
    ax.set_xlabel("Time [hr]")
    ax.set_ylabel("Density [kg/m³]")
    ax.legend(fontsize=7.5)

    # Panel 3: Orbit 06D escape altitude & 06B/07D altitude
    ax = axes[1, 0]
    for cid, color in [("Orbit_06B", "#2563eb"), ("Orbit_07D", "#10b981"), ("Orbit_06D", "#ef4444")]:
        entry = omap[cid]
        sB = next(s for s in entry["sims"] if s["sim"].endswith("sim_B"))
        ax.plot(sB["ref"]["time"] / 3600.0, sB["ref"]["altitudeMsl_m"] / 1000.0, color=color, lw=1.0, alpha=0.5)
        ax.plot(entry["ours"]["time"] / 3600.0, entry["ours"]["altitudeMsl_m"] / 1000.0, "--", color=color, lw=1.4, label=cid)
    ax.set_title("Orbital Altitude: Drag (06B, 07D) & Escape (06D)")
    ax.set_xlabel("Time [hr]")
    ax.set_ylabel("Altitude MSL [km]")
    ax.legend(fontsize=7.5)

    # Panel 4: Gravity-gradient attitude pitch angle (10A & 11)
    ax = axes[1, 1]
    for cid, color in [("Orbit_10A", "#2563eb"), ("Orbit_11", "#ef4444")]:
        entry = omap[cid]
        sB = next(s for s in entry["sims"] if s["sim"].endswith("sim_B"))
        ax.plot(sB["ref"]["time"] / 3600.0, np.degrees(sB["ref"]["eulerAngle_rad_Pitch"]), color=color, lw=1.0, alpha=0.5)
        ax.plot(entry["ours"]["time"] / 3600.0, np.degrees(entry["ours"]["eulerAngle_rad_Pitch"]), "--", color=color, lw=1.4, label=f"{cid} (Rumoca)")
    ax.set_title("Gravity-Gradient LVLH Pitch Dynamics (10A, 11)")
    ax.set_xlabel("Time [hr]")
    ax.set_ylabel("LVLH Pitch [deg]")
    ax.legend(fontsize=7.5)

    fig.suptitle("NESC Orbital Check-cases (26 Scenarios): Rumoca 13-State vs SIM B", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "orbital_cases_validation.png", dpi=150)
    plt.close(fig)
