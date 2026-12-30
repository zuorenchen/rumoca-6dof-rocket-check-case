"""JSON metrics export, CI Markdown summary, and CLI entrypoint for NESC validation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from validation.nesc.metrics import (
    ORBITAL_CASE_IDS,
    ORBITAL_DESCRIPTIONS,
    PASSIVE_CASE_IDS,
    PASSIVE_DESCRIPTIONS,
    RESULTS_DIR,
    compare_case17,
    compare_orbital_case,
    compare_passive_case,
)
from validation.nesc.plots import make_orbital_plot, make_plots


def _load_timings() -> dict[str, dict[str, float]]:
    tpath = RESULTS_DIR / "sim_timings.json"
    if not tpath.exists():
        return {}
    return json.loads(tpath.read_text(encoding="utf-8"))


def _fmt_timing(timings: dict[str, dict[str, float]], key: str) -> tuple[str, str]:
    entry = timings.get(key)
    if not entry:
        return "—", "—"
    return f"{entry['solve_ms']:.1f}", f"{entry['solve_rtf']:.0f}×"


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
