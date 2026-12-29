#!/usr/bin/env python3
"""Compare Rumoca check-case outputs against NASA NESC reference CSVs and generate plots."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
REF_DATA = REPO_ROOT / "reference" / "data"
RESULTS_DIR = REPO_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

PASSIVE_CASE_IDS = [
    "Atmos_01", "Atmos_02", "Atmos_03", "Atmos_04", "Atmos_05",
    "Atmos_06", "Atmos_07", "Atmos_08", "Atmos_09", "Atmos_10",
]
ATMOS_CASE_IDS = [*PASSIVE_CASE_IDS, "Atmos_17"]


def load_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", newline="") as fp:
        reader = csv.DictReader(fp)
        cols: dict[str, list[float]] = {k: [] for k in (reader.fieldnames or [])}
        for row in reader:
            for k, v in row.items():
                if k is None:
                    continue
                cols[k].append(float(v) if v not in ("", None) else math.nan)
    return {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}


def interp_series(t_ref: np.ndarray, t_src: np.ndarray, y_src: np.ndarray) -> np.ndarray:
    return np.interp(t_ref, t_src, y_src)


def _ecef_ft_from_lla(lat_deg: np.ndarray, lon_deg: np.ndarray, alt_ft: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from ic_builder import E2, FT2M, RE_WGS84
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    h = alt_ft * FT2M
    sp, cp = np.sin(lat), np.cos(lat)
    sl, cl = np.sin(lon), np.cos(lon)
    n = RE_WGS84 / np.sqrt(1.0 - E2 * sp * sp)
    return (n + h) * cp * cl / FT2M, (n + h) * cp * sl / FT2M, (n * (1.0 - E2) + h) * sp / FT2M


def pos_err_ft(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return (t_common, 3D position difference [ft]) evaluated on a's timestamps."""
    ta, tb = a["time"], b["time"]
    t_max = min(ta[-1], tb[-1])
    mask = ta <= t_max + 1e-9
    t = ta[mask]
    if "eiPosition_ft_X" in a and "eiPosition_ft_X" in b:
        dx = a["eiPosition_ft_X"][mask] - interp_series(t, tb, b["eiPosition_ft_X"])
        dy = a["eiPosition_ft_Y"][mask] - interp_series(t, tb, b["eiPosition_ft_Y"])
        dz = a["eiPosition_ft_Z"][mask] - interp_series(t, tb, b["eiPosition_ft_Z"])
    elif "gePosition_ft_X" in a and "gePosition_ft_X" in b:
        dx = a["gePosition_ft_X"][mask] - interp_series(t, tb, b["gePosition_ft_X"])
        dy = a["gePosition_ft_Y"][mask] - interp_series(t, tb, b["gePosition_ft_Y"])
        dz = a["gePosition_ft_Z"][mask] - interp_series(t, tb, b["gePosition_ft_Z"])
    else:
        ax, ay, az = _ecef_ft_from_lla(a["latitude_deg"][mask], a["longitude_deg"][mask], a["altitudeMsl_ft"][mask])
        bx, by, bz = _ecef_ft_from_lla(
            interp_series(t, tb, b["latitude_deg"]),
            interp_series(t, tb, b["longitude_deg"]),
            interp_series(t, tb, b["altitudeMsl_ft"]),
        )
        dx, dy, dz = ax - bx, ay - by, az - bz
    return t, np.sqrt(dx * dx + dy * dy + dz * dz)


PASSIVE_DESCRIPTIONS: dict[str, str] = {
    "Atmos_01": "Dropped sphere, dragless",
    "Atmos_02": "Tumbling brick, no damping",
    "Atmos_03": "Tumbling brick, damped",
    "Atmos_04": "Sphere drop, round, non-rot, 1/r²",
    "Atmos_05": "Sphere drop, round, rot, 1/r²",
    "Atmos_06": "Dropped sphere, CD=0.1, WGS-84",
    "Atmos_07": "Steady wind (+20 ft/s E)",
    "Atmos_08": "2D wind shear (-20 ft/s + 0.003 h)",
    "Atmos_09": "Eastward cannonball",
    "Atmos_10": "Northward cannonball / Coriolis",
}

ORBITAL_DESCRIPTIONS: dict[str, str] = {
    "Orbit_02": "2-body propagation, ISS",
    "Orbit_03A": "4×4 GEM-T1 gravity, ISS",
    "Orbit_03B": "8×8 GEM-T1 gravity, ISS",
    "Orbit_04": "Sun/Moon 3rd-body, ISS",
    "Orbit_05A": "MET, min solar (F10.7=70, Ap=0)",
    "Orbit_05B": "MET, mean solar (F10.7=128.8, Ap=15.7)",
    "Orbit_05C": "MET, max solar (F10.7=250, Ap=25)",
    "Orbit_06A": "Sphere drag, fixed ρ=1.4e-12",
    "Orbit_06B": "Sphere drag, dynamic MET",
    "Orbit_06C": "Plane-change pulse (-29 kN Y)",
    "Orbit_06D": "Escape pulse to 105,600 km (+66.4 kN X)",
    "Orbit_07A": "Ellip, 4×4 + 3rd-body",
    "Orbit_07B": "Ellip, 8×8 + 3rd-body",
    "Orbit_07C": "Ellip, 4×4 + 3rd-body + MET drag",
    "Orbit_07D": "Ellip, 8×8 + 3rd-body + MET drag",
    "Orbit_08A": "ISS torque-free, zero inertial rate",
    "Orbit_08B": "ISS torque-free, zero LVLH rate",
    "Orbit_09A": "ISS +10 N·m X torque, zero inertial",
    "Orbit_09B": "ISS +10 N·m X torque, zero LVLH",
    "Orbit_09C": "ISS +10 N, +10 N·m X, zero inertial",
    "Orbit_09D": "ISS +10 N, +10 N·m X, zero LVLH",
    "Orbit_10A": "GG cylinder, circ, zero LVLH rate",
    "Orbit_10B": "GG cylinder, circ, +0.01°/s pitch",
    "Orbit_10C": "GG cylinder, ellip, zero LVLH rate",
    "Orbit_10D": "GG cylinder, ellip, +0.01°/s pitch",
    "Orbit_11": "Full ISS: 8×8 + 3B + MET drag + GG",
}


def vel_err_fps(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (t_common, 3D ECI velocity difference [ft/s]) evaluated on a's timestamps."""
    vcols = ("eiVelocity_ft_s_X", "eiVelocity_ft_s_Y", "eiVelocity_ft_s_Z")
    ta, tb = a["time"], b["time"]
    t_max = min(ta[-1], tb[-1])
    mask = ta <= t_max + 1e-9
    t = ta[mask]
    if not all(c in a and c in b for c in vcols):
        return t, None
    dvx = a[vcols[0]][mask] - interp_series(t, tb, b[vcols[0]])
    dvy = a[vcols[1]][mask] - interp_series(t, tb, b[vcols[1]])
    dvz = a[vcols[2]][mask] - interp_series(t, tb, b[vcols[2]])
    return t, np.sqrt(dvx * dvx + dvy * dvy + dvz * dvz)


def angle_diff_deg(a_deg: np.ndarray, b_deg: np.ndarray) -> np.ndarray:
    """Trigonometric wrapped angle difference (NASA Vol. II Eq. 37) in degrees."""
    a = np.radians(a_deg)
    b = np.radians(b_deg)
    return np.degrees(np.arctan2(np.sin(a) * np.cos(b) - np.cos(a) * np.sin(b),
                                 np.cos(a) * np.cos(b) + np.sin(a) * np.sin(b)))


def compare_passive_case(case_id: str) -> dict[str, Any]:
    our_csv = RESULTS_DIR / f"{case_id.lower()}_rumoca.csv"
    ours = load_csv(our_csv)
    case_dir = REF_DATA / case_id
    sim_csvs = sorted(case_dir.rglob("*.csv"))
    eul_cols = ("eulerAngle_deg_Roll", "eulerAngle_deg_Pitch", "eulerAngle_deg_Yaw")
    rate_cols = (
        "bodyAngularRateWrtEi_deg_s_Roll",
        "bodyAngularRateWrtEi_deg_s_Pitch",
        "bodyAngularRateWrtEi_deg_s_Yaw",
    )
    metrics = []
    for sp in sim_csvs:
        ref = load_csv(sp)
        t, dr = pos_err_ft(ref, ours)
        _, dv = vel_err_fps(ref, ours)
        final_vel = float(dv[-1]) if dv is not None else math.nan
        max_vel = float(np.nanmax(dv)) if dv is not None else math.nan
        alt_err = np.abs(ref["altitudeMsl_ft"][: t.size] - interp_series(t, ours["time"], ours["altitudeMsl_ft"]))
        max_eul = math.nan
        if all(c in ref and c in ours for c in eul_cols):
            e_errs = [
                np.nanmax(np.abs(angle_diff_deg(ref[c][: t.size], interp_series(t, ours["time"], ours[c]))))
                for c in eul_cols
            ]
            max_eul = float(max(e_errs))
        max_rate = math.nan
        if all(c in ref and c in ours for c in rate_cols):
            r_errs = [
                np.nanmax(np.abs(ref[c][: t.size] - interp_series(t, ours["time"], ours[c])))
                for c in rate_cols
            ]
            max_rate = float(max(r_errs))
        metrics.append({
            "sim": sp.stem,
            "final_pos_err_ft": float(dr[-1]),
            "max_pos_err_ft": float(np.nanmax(dr)),
            "final_vel_err_fps": final_vel,
            "max_vel_err_fps": max_vel,
            "max_alt_err_ft": float(np.nanmax(alt_err)),
            "max_euler_err_deg": max_eul,
            "max_rate_err_deg_s": max_rate,
            "ref": ref,
        })
    return {"case": case_id, "ours": ours, "sims": metrics}


def compare_case17() -> dict[str, Any]:
    ours_py = load_csv(RESULTS_DIR / "case17_rumoca.csv")
    ours_c = load_csv(RESULTS_DIR / "case17_c.csv")
    c17_dir = REF_DATA / "Atmos_17" / "Atmos_17_TwoStageRocketToOrbit"
    sim04 = load_csv(c17_dir / "Atmos_17_sim_04.csv")
    sim05 = load_csv(c17_dir / "Atmos_17_sim_05.csv")
    sim06 = load_csv(c17_dir / "Atmos_17_sim_06.csv")

    t, dr_py_04 = pos_err_ft(sim04, ours_py)
    _, dr_c_04 = pos_err_ft(sim04, ours_c)
    _, dr_05_04 = pos_err_ft(sim04, sim05)
    _, dr_py_c = pos_err_ft(ours_py, ours_c)
    _, dv_py_04 = vel_err_fps(sim04, ours_py)
    _, dv_c_04 = vel_err_fps(sim04, ours_c)
    _, dv_05_04 = vel_err_fps(sim04, sim05)

    def max_diff(col: str, ref: dict[str, np.ndarray], src: dict[str, np.ndarray]) -> tuple[float, float]:
        d = ref[col] - interp_series(ref["time"], src["time"], src[col])
        return float(np.nanmax(np.abs(d))), float(d[-1])

    col_report = {}
    for col in [
        "altitudeMsl_ft", "longitude_deg", "latitude_deg",
        "eulerAngle_deg_Pitch", "eulerAngle_deg_Yaw", "eulerAngle_deg_Roll",
        "bodyAngularRateWrtEi_deg_s_Pitch", "localGravity_ft_s2",
        "ambientTemperature_dgR", "airDensity_slug_ft3", "speedOfSound_ft_s",
        "aero_bodyForce_lbf_X", "aero_bodyForce_lbf_Z", "aero_bodyMoment_ftlbf_M",
        "dynamicPressure_lbf_ft2", "mach",
    ]:
        col_report[col] = {
            "py_vs_04": max_diff(col, sim04, ours_py),
            "c_vs_04": max_diff(col, sim04, ours_c),
            "05_vs_04": max_diff(col, sim04, sim05),
        }

    if dv_py_04 is not None and dv_c_04 is not None and dv_05_04 is not None:
        col_report["eiVelocity_3d_ft_s"] = {
            "py_vs_04": (float(np.nanmax(dv_py_04)), float(dv_py_04[-1])),
            "c_vs_04": (float(np.nanmax(dv_c_04)), float(dv_c_04[-1])),
            "05_vs_04": (float(np.nanmax(dv_05_04)), float(dv_05_04[-1])),
        }

    # Phase-wise peak 3D position error [ft]
    phases = {}
    for pname, t0, t1 in [
        ("S1_burn [0, 37.38s]", 0.0, 37.38),
        ("Coast [37.38, 134.17s]", 37.38, 134.17),
        ("S2_burn [134.17, 195.36s]", 134.17, 195.36),
        ("Orbit [195.36, 200s]", 195.36, 200.0),
    ]:
        m = (t >= t0) & (t <= t1)
        phases[pname] = {
            "py_max_ft": float(np.max(dr_py_04[m])),
            "c_max_ft": float(np.max(dr_c_04[m])),
            "05_max_ft": float(np.max(dr_05_04[m])),
        }

    return {
        "ours_py": ours_py,
        "ours_c": ours_c,
        "sim04": sim04,
        "sim05": sim05,
        "sim06": sim06,
        "t": t,
        "dr_py_04": dr_py_04,
        "dr_c_04": dr_c_04,
        "dr_05_04": dr_05_04,
        "dr_py_c": dr_py_c,
        "dv_py_04": dv_py_04,
        "dv_c_04": dv_c_04,
        "dv_05_04": dv_05_04,
        "col_report": col_report,
        "phases": phases,
    }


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


def _load_timings() -> dict[str, dict[str, float]]:
    import json

    tpath = RESULTS_DIR / "sim_timings.json"
    if not tpath.exists():
        return {}
    return json.loads(tpath.read_text(encoding="utf-8"))


def _fmt_timing(timings: dict[str, dict[str, float]], key: str) -> tuple[str, str]:
    entry = timings.get(key)
    if not entry:
        return "—", "—"
    return f"{entry['solve_ms']:.1f}", f"{entry['solve_rtf']:.0f}×"


ORBITAL_CASE_IDS = [
    "Orbit_02", "Orbit_03A", "Orbit_03B", "Orbit_04",
    "Orbit_05A", "Orbit_05B", "Orbit_05C",
    "Orbit_06A", "Orbit_06B", "Orbit_06C", "Orbit_06D",
    "Orbit_07A", "Orbit_07B", "Orbit_07C", "Orbit_07D",
    "Orbit_08A", "Orbit_08B",
    "Orbit_09A", "Orbit_09B", "Orbit_09C", "Orbit_09D",
    "Orbit_10A", "Orbit_10B", "Orbit_10C", "Orbit_10D",
    "Orbit_11",
]


def _is_corrupted_orbital_ref(ref: dict[str, np.ndarray]) -> bool:
    if "eiPosition_m_X" not in ref or ref["time"].size == 0:
        return True
    rmag = np.sqrt(ref["eiPosition_m_X"] ** 2 + ref["eiPosition_m_Y"] ** 2 + ref["eiPosition_m_Z"] ** 2)
    if float(np.nanmax(rmag)) < 1.0e6:
        return True
    if "airDensity_kg_m3" in ref:
        rho = ref["airDensity_kg_m3"]
        if np.any(np.isfinite(rho)) and float(np.nanmin(rho)) < -1.0e-20:
            return True
    return False


def compare_orbital_case(case_id: str) -> dict[str, Any]:
    our_csv = RESULTS_DIR / f"{case_id.lower()}_rumoca.csv"
    ours = load_csv(our_csv)
    case_dir = REF_DATA / case_id
    sim_csvs = sorted(case_dir.rglob("*.csv"))
    eul_cols = ("eulerAngle_rad_Roll", "eulerAngle_rad_Pitch", "eulerAngle_rad_Yaw")
    rate_cols = (
        "bodyAngularRateWrtEi_rad_s_Roll",
        "bodyAngularRateWrtEi_rad_s_Pitch",
        "bodyAngularRateWrtEi_rad_s_Yaw",
    )
    metrics = []
    skipped = []
    for sp in sim_csvs:
        ref = load_csv(sp)
        if _is_corrupted_orbital_ref(ref):
            skipped.append(sp.stem)
            continue
        tr = ref["time"]
        t_max = min(tr[-1], ours["time"][-1])
        mask = tr <= t_max + 1e-6
        t = tr[mask]
        dx = ref["eiPosition_m_X"][mask] - interp_series(t, ours["time"], ours["eiPosition_m_X"])
        dy = ref["eiPosition_m_Y"][mask] - interp_series(t, ours["time"], ours["eiPosition_m_Y"])
        dz = ref["eiPosition_m_Z"][mask] - interp_series(t, ours["time"], ours["eiPosition_m_Z"])
        dr_eci = np.sqrt(dx * dx + dy * dy + dz * dz)

        max_ecef = math.nan
        if "gePosition_m_X" in ref:
            ex = ref["gePosition_m_X"][mask] - interp_series(t, ours["time"], ours["gePosition_m_X"])
            ey = ref["gePosition_m_Y"][mask] - interp_series(t, ours["time"], ours["gePosition_m_Y"])
            ez = ref["gePosition_m_Z"][mask] - interp_series(t, ours["time"], ours["gePosition_m_Z"])
            max_ecef = float(np.nanmax(np.sqrt(ex * ex + ey * ey + ez * ez)))

        max_eul_deg = math.nan
        if all(c in ref for c in eul_cols):
            e_errs = [
                np.nanmax(np.abs(angle_diff_deg(np.degrees(ref[c][mask]), np.degrees(interp_series(t, ours["time"], ours[c])))))
                for c in eul_cols
            ]
            max_eul_deg = float(max(e_errs))

        max_rate_deg_s = math.nan
        if all(c in ref for c in rate_cols):
            r_errs = [
                np.nanmax(np.abs(np.degrees(ref[c][mask] - interp_series(t, ours["time"], ours[c]))))
                for c in rate_cols
            ]
            max_rate_deg_s = float(max(r_errs))

        med_rho_rel = math.nan
        max_rho_rel = math.nan
        if "airDensity_kg_m3" in ref:
            r_ref = ref["airDensity_kg_m3"][mask]
            r_our = interp_series(t, ours["time"], ours["airDensity_kg_m3"])
            valid = np.isfinite(r_ref) & (r_ref > 1.0e-18) & (r_our > 0.0)
            if np.any(valid) and float(np.nanstd(r_our[valid])) > 0.0:
                rel = np.abs(r_our[valid] - r_ref[valid]) / r_ref[valid]
                med_rho_rel = float(np.median(rel))
                max_rho_rel = float(np.max(rel))

        med_temp_err_k = math.nan
        if "ambientTemperature_dgK" in ref:
            t_ref = ref["ambientTemperature_dgK"][mask]
            t_our = interp_series(t, ours["time"], ours["ambientTemperature_dgK"])
            valid = np.isfinite(t_ref) & (t_ref > 0.0)
            if np.any(valid):
                med_temp_err_k = float(np.median(np.abs(t_our[valid] - t_ref[valid])))

        final_vel_mps = math.nan
        max_vel_mps = math.nan
        vcols = ("eiVelocity_m_s_X", "eiVelocity_m_s_Y", "eiVelocity_m_s_Z")
        if all(c in ref and c in ours for c in vcols):
            vx = ref[vcols[0]][mask] - interp_series(t, ours["time"], ours[vcols[0]])
            vy = ref[vcols[1]][mask] - interp_series(t, ours["time"], ours[vcols[1]])
            vz = ref[vcols[2]][mask] - interp_series(t, ours["time"], ours[vcols[2]])
            dv = np.sqrt(vx * vx + vy * vy + vz * vz)
            final_vel_mps = float(dv[-1])
            max_vel_mps = float(np.nanmax(dv))

        metrics.append({
            "sim": sp.stem,
            "final_eci_err_m": float(dr_eci[-1]),
            "max_eci_err_m": float(np.nanmax(dr_eci)),
            "final_vel_err_mps": final_vel_mps,
            "max_vel_err_mps": max_vel_mps,
            "max_ecef_err_m": max_ecef,
            "max_eul_err_deg": max_eul_deg,
            "max_rate_err_deg_s": max_rate_deg_s,
            "med_rho_rel": med_rho_rel,
            "max_rho_rel": max_rho_rel,
            "med_temp_err_k": med_temp_err_k,
            "ref": ref,
        })
    return {"case": case_id, "ours": ours, "sims": metrics, "skipped": skipped}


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


def _clean_json(val: Any) -> Any:
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, dict):
        return {k: _clean_json(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_clean_json(v) for v in val]
    return val


def _write_metrics_json(
    path: Path,
    passive_res: list[dict[str, Any]],
    c17: dict[str, Any],
    orb_res: list[dict[str, Any]],
    timings: dict[str, dict[str, Any]],
) -> None:
    import json

    passive_rows = []
    for entry in passive_res:
        cid = entry["case"]
        sims = entry["sims"]
        sim04 = next((s for s in sims if s["sim"].endswith("sim_04")), sims[0])
        fin_errs = [s["final_pos_err_ft"] for s in sims]
        t_entry = timings.get(cid, {})
        passive_rows.append({
            "case_id": cid,
            "description": PASSIVE_DESCRIPTIONS.get(cid, ""),
            "n_sims": len(sims),
            "final_pos_err_ft": sim04["final_pos_err_ft"],
            "max_pos_err_ft": sim04["max_pos_err_ft"],
            "max_vel_err_fps": sim04["max_vel_err_fps"],
            "max_alt_err_ft": sim04["max_alt_err_ft"],
            "max_euler_err_deg": sim04["max_euler_err_deg"],
            "max_rate_err_deg_s": sim04["max_rate_err_deg_s"],
            "ensemble_best_ft": float(min(fin_errs)),
            "ensemble_median_ft": float(np.median(fin_errs)),
            "solve_ms": t_entry.get("solve_ms"),
            "solve_rtf": t_entry.get("solve_rtf"),
        })

    c17_t = timings.get("Atmos_17", {})
    c17_cols = {
        col: {
            "py_max": d["py_vs_04"][0],
            "py_end": d["py_vs_04"][1],
            "c_max": d["c_vs_04"][0],
            "c_end": d["c_vs_04"][1],
            "sim05_max": d["05_vs_04"][0],
            "sim05_end": d["05_vs_04"][1],
        }
        for col, d in c17["col_report"].items()
    }
    dv_py = c17.get("dv_py_04")
    dv_c = c17.get("dv_c_04")
    dv_05 = c17.get("dv_05_04")
    case17_obj = {
        "final_pos_err_ft": {
            "py": float(c17["dr_py_04"][-1]),
            "c": float(c17["dr_c_04"][-1]),
            "sim05": float(c17["dr_05_04"][-1]),
            "py_vs_c": float(c17["dr_py_c"][-1]),
        },
        "max_pos_err_ft": {
            "py": float(np.nanmax(c17["dr_py_04"])),
            "c": float(np.nanmax(c17["dr_c_04"])),
            "sim05": float(np.nanmax(c17["dr_05_04"])),
        },
        "max_vel_err_fps": {
            "py": float(np.nanmax(dv_py)) if dv_py is not None else None,
            "c": float(np.nanmax(dv_c)) if dv_c is not None else None,
            "sim05": float(np.nanmax(dv_05)) if dv_05 is not None else None,
        },
        "phases": c17["phases"],
        "col_report": c17_cols,
        "events_py": c17_t.get("events"),
        "events_sim04_ref": {
            "t_bo1": 37.380642,
            "t_stage": 134.170644,
            "t_bo2": 195.364140,
        },
        "solve_ms_py": c17_t.get("solve_ms"),
        "solve_rtf_py": c17_t.get("solve_rtf"),
    }

    orbital_rows = []
    for entry in orb_res:
        cid = entry["case"]
        sims = entry["sims"]
        sB = next((s for s in sims if s["sim"].endswith("sim_B")), sims[0])
        sC = next((s for s in sims if s["sim"].endswith("sim_C")), None)
        t_entry = timings.get(cid, {})
        med_rho_pct: float | None = None
        if cid != "Orbit_06A" and math.isfinite(sB["med_rho_rel"]):
            med_rho_pct = float(100.0 * sB["med_rho_rel"])
        orbital_rows.append({
            "case_id": cid,
            "description": ORBITAL_DESCRIPTIONS.get(cid, ""),
            "n_sims": len(sims),
            "skipped": list(entry["skipped"]),
            "final_eci_err_m": sB["final_eci_err_m"],
            "max_eci_err_m": sB["max_eci_err_m"],
            "final_vel_err_mps": sB["final_vel_err_mps"],
            "max_vel_err_mps": sB["max_vel_err_mps"],
            "max_ecef_err_m": sB["max_ecef_err_m"],
            "max_eul_err_deg": sB["max_eul_err_deg"],
            "max_rate_err_deg_s": sB["max_rate_err_deg_s"],
            "med_rho_rel_pct": med_rho_pct,
            "med_temp_err_k": sB["med_temp_err_k"],
            "sim_c_final_eci_err_m": sC["final_eci_err_m"] if sC is not None else None,
            "solve_ms": t_entry.get("solve_ms"),
            "solve_rtf": t_entry.get("solve_rtf"),
        })

    p_ms = [r["solve_ms"] for r in passive_rows if isinstance(r["solve_ms"], (int, float))]
    o_ms = [r["solve_ms"] for r in orbital_rows if isinstance(r["solve_ms"], (int, float))]
    o_rtf = [r["solve_rtf"] for r in orbital_rows if isinstance(r["solve_rtf"], (int, float))]
    c17_ms = c17_t.get("solve_ms")
    all_ms = sum(p_ms) + (float(c17_ms) if isinstance(c17_ms, (int, float)) else 0.0) + sum(o_ms)
    runtime_summary = {
        "atmos_passive_total_ms": float(sum(p_ms)) if p_ms else None,
        "atmos_passive_med_ms": float(np.median(p_ms)) if p_ms else None,
        "atmos_17_py_ms": float(c17_ms) if isinstance(c17_ms, (int, float)) else None,
        "orbital_total_ms": float(sum(o_ms)) if o_ms else None,
        "orbital_med_ms": float(np.median(o_ms)) if o_ms else None,
        "orbital_min_rtf": float(min(o_rtf)) if o_rtf else None,
        "orbital_max_rtf": float(max(o_rtf)) if o_rtf else None,
        "all_37_total_ms": float(all_ms) if (p_ms or o_ms) else None,
    }

    payload = _clean_json({
        "passive": passive_rows,
        "case17": case17_obj,
        "orbital": orbital_rows,
        "runtime_summary": runtime_summary,
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _append_markdown_summary(
    path: Path,
    passive_res: list[dict[str, Any]],
    c17: dict[str, Any],
    orb_res: list[dict[str, Any]],
    timings: dict[str, dict[str, float]],
) -> None:
    lines = [
        "## NESC 6-DoF Validation Summary",
        "",
        "### Passive Stepping-Stone Cases (`t = 30 s`, final 3D diff vs SIM 04)",
        "| Case | vs SIM 04 [ft] | Best Ensemble [ft] | Max Euler Err [deg] | Max Rate Err [deg/s] | Py DOP853 Solve [ms] | RTF |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for entry in passive_res:
        sim04 = next((s for s in entry["sims"] if s["sim"].endswith("sim_04")), None)
        sim04_err = sim04["final_pos_err_ft"] if sim04 else math.nan
        sim04_eul = sim04["max_euler_err_deg"] if sim04 else math.nan
        sim04_rate = sim04["max_rate_err_deg_s"] if sim04 else math.nan
        best_err = min(s["final_pos_err_ft"] for s in entry["sims"])
        ms_s, rtf_s = _fmt_timing(timings, entry["case"])
        lines.append(
            f"| `{entry['case']}` | {sim04_err:.3f} | {best_err:.3f} | {sim04_eul:.4f} | {sim04_rate:.4f} | {ms_s} | {rtf_s} |"
        )

    ms17, rtf17 = _fmt_timing(timings, "Atmos_17")
    lines.extend([
        "",
        "### Check-case 17 (`t = 200 s`, 3D ECI position diff vs SIM 04)",
        "| Run | S1 Burn [ft] | Coast [ft] | S2 Burn [ft] | Orbit [ft] | Final (`200 s`) [ft] | Solve [ms] | RTF |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    p = c17["phases"]
    keys = [
        "S1_burn [0, 37.38s]",
        "Coast [37.38, 134.17s]",
        "S2_burn [134.17, 195.36s]",
        "Orbit [195.36, 200s]",
    ]
    lines.append(
        "| **Rumoca (Py DOP853)** | "
        + " | ".join(f"{p[k]['py_max_ft']:.3f}" for k in keys)
        + f" | **{c17['dr_py_04'][-1]:.4f}** | {ms17} | {rtf17} |"
    )
    lines.append(
        "| **Rumoca (C99 RK4, `dt=2 ms`)** | "
        + " | ".join(f"{p[k]['c_max_ft']:.3f}" for k in keys)
        + f" | **{c17['dr_c_04'][-1]:.4f}** | — | — |"
    )
    lines.append(
        "| NESC SIM 05 (1 kHz ref) | "
        + " | ".join(f"{p[k]['05_max_ft']:.3f}" for k in keys)
        + f" | {c17['dr_05_04'][-1]:.4f} | — | — |"
    )
    if orb_res:
        lines.extend([
            "",
            "### Orbital Check-cases (`t = 28800 s`, vs SIM B)",
            "| Case | Final ECI [m] | Max ECI Vel [m/s] | Max ECEF [m] | Max LVLH Euler [deg] | Max Rate [deg/s] | Med ρ Err [%] | Solve [ms] | RTF |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for entry in orb_res:
            sB = next((s for s in entry["sims"] if s["sim"].endswith("sim_B")), entry["sims"][0])
            ms_o, rtf_o = _fmt_timing(timings, entry["case"])
            rho_s = "—" if (entry["case"] == "Orbit_06A" or math.isnan(sB["med_rho_rel"])) else f"{100.0 * sB['med_rho_rel']:.2f}"
            vel_s = "—" if math.isnan(sB["max_vel_err_mps"]) else f"{sB['max_vel_err_mps']:.4f}"
            lines.append(
                f"| `{entry['case']}` | {sB['final_eci_err_m']:.3f} | {vel_s} | {sB['max_ecef_err_m']:.3f} | "
                f"{sB['max_eul_err_deg']:.4f} | {sB['max_rate_err_deg_s']:.5f} | {rho_s} | {ms_o} | {rtf_o} |"
            )
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Compare Rumoca trajectories against NESC reference CSVs.")
    parser.add_argument("--markdown-summary", default="", help="Append Markdown validation summary to this file.")
    parser.add_argument(
        "--json-out",
        default=str(RESULTS_DIR / "nesc_metrics.json"),
        help="Write structured NESC validation metrics JSON to this path (empty string disables).",
    )
    args = parser.parse_args()

    passive_res = [compare_passive_case(c) for c in PASSIVE_CASE_IDS]
    c17 = compare_case17()
    orb_res = [compare_orbital_case(c) for c in ORBITAL_CASE_IDS if (RESULTS_DIR / f"{c.lower()}_rumoca.csv").exists()]
    timings = _load_timings()
    make_plots(passive_res, c17)
    if orb_res:
        make_orbital_plot(orb_res)
    if args.json_out:
        _write_metrics_json(Path(args.json_out), passive_res, c17, orb_res, timings)

    print("=== Passive Stepping-Stone Cases (3D ECI final pos diff [ft] & Py DOP853 runtime) ===")
    for entry in passive_res:
        errs = ", ".join(f"{s['sim']}:{s['final_pos_err_ft']:.3f}" for s in entry["sims"])
        ms_s, rtf_s = _fmt_timing(timings, entry["case"])
        sim04 = next((s for s in entry["sims"] if s["sim"].endswith("sim_04")), None)
        rot_s = ""
        if sim04 and not math.isnan(sim04["max_rate_err_deg_s"]):
            rot_s = f", eul={sim04['max_euler_err_deg']:.4f} deg, rate={sim04['max_rate_err_deg_s']:.4f} deg/s"
        print(f"  {entry['case']} (solve={ms_s} ms, {rtf_s} RT{rot_s}): {errs}")

    print("\n=== Case 17 3D ECI Position Diff at t = 200 s [ft] ===")
    ms17, rtf17 = _fmt_timing(timings, "Atmos_17")
    print(f"  Rumoca (Py DOP853) vs SIM 04: {c17['dr_py_04'][-1]:.4f} ft (max {np.max(c17['dr_py_04']):.4f} ft, solve={ms17} ms, {rtf17} RT)")
    print(f"  Rumoca (C99 RK4)   vs SIM 04: {c17['dr_c_04'][-1]:.4f} ft (max {np.max(c17['dr_c_04']):.4f} ft)")
    print(f"  NESC SIM 05 (1kHz) vs SIM 04: {c17['dr_05_04'][-1]:.4f} ft (max {np.max(c17['dr_05_04']):.4f} ft)")
    print(f"  Rumoca (Py) vs Rumoca (C99):  {c17['dr_py_c'][-1]:.4f} ft")

    print("\n=== Case 17 Phase-wise Max 3D ECI Diff vs SIM 04 [ft] ===")
    for pname, d in c17["phases"].items():
        print(f"  {pname:28s}: Py={d['py_max_ft']:.3f}  C={d['c_max_ft']:.3f}  SIM05={d['05_max_ft']:.3f}")

    print("\n=== Case 17 Key Column Max |Error| vs SIM 04 ===")
    for col, d in c17["col_report"].items():
        print(
            f"  {col:34s}: Py={d['py_vs_04'][0]:.4e} (end {d['py_vs_04'][1]:.3e}) | "
            f"C={d['c_vs_04'][0]:.4e} | SIM05={d['05_vs_04'][0]:.4e}"
        )

    if orb_res:
        print("\n=== Orbital Check-cases vs SIM B (t = 28800 s) ===")
        for entry in orb_res:
            sB = next((s for s in entry["sims"] if s["sim"].endswith("sim_B")), entry["sims"][0])
            ms_o, rtf_o = _fmt_timing(timings, entry["case"])
            rho_s = "" if math.isnan(sB["med_rho_rel"]) else f", med_rho={100.0*sB['med_rho_rel']:.2f}%"
            sk_s = f" [skipped: {','.join(entry['skipped'])}]" if entry["skipped"] else ""
            print(
                f"  {entry['case']:10s} (solve={ms_o} ms, {rtf_o} RT): "
                f"ECI_end={sB['final_eci_err_m']:.3f} m, ECEF_max={sB['max_ecef_err_m']:.3f} m, "
                f"eul={sB['max_eul_err_deg']:.4f} deg, rate={sB['max_rate_err_deg_s']:.5f} deg/s{rho_s}{sk_s}"
            )

    if args.markdown_summary:
        _append_markdown_summary(Path(args.markdown_summary), passive_res, c17, orb_res, timings)


if __name__ == "__main__":
    main()
