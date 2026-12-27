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


def _append_markdown_summary(
    path: Path,
    passive_res: list[dict[str, Any]],
    c17: dict[str, Any],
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
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fp:
        fp.write("\n".join(lines) + "\n")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Compare Rumoca trajectories against NESC reference CSVs.")
    parser.add_argument("--markdown-summary", default="", help="Append Markdown validation summary to this file.")
    args = parser.parse_args()

    passive_res = [
        compare_passive_case(c)
        for c in [
            "Atmos_01", "Atmos_02", "Atmos_03", "Atmos_04", "Atmos_05",
            "Atmos_06", "Atmos_07", "Atmos_08", "Atmos_09", "Atmos_10",
        ]
    ]
    c17 = compare_case17()
    timings = _load_timings()
    make_plots(passive_res, c17)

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

    if args.markdown_summary:
        _append_markdown_summary(Path(args.markdown_summary), passive_res, c17, timings)


if __name__ == "__main__":
    main()
