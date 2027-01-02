#!/usr/bin/env python3
"""Run NASA HL-20 reentry check-cases on the lean `unified_hl20` hybrid 6-DoF plant."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from controller.hl20_fcs import HL20FlightControlSystem
from sim.py.case_config import find_case_toml, load_case_config
from sim.py.hl20_aero import HL20AeroModel, load_hl20_params
from sim.py.hl20_appf import run_all_appf_overlays
from sim.py.hl20_trim import make_hl20_plant_params, solve_hl20_trim
from sim.py.plant_wrapper import CPlant

DEFAULT_OUT_DIR = REPO_ROOT / "results" / "reentry"


def run_static_shots(
    aero: HL20AeroModel | None = None,
    *,
    shots_path: Path | None = None,
    tol_override: float | None = None,
) -> dict[str, Any]:
    model = aero or HL20AeroModel()
    if shots_path is None:
        cfg_static = load_case_config(find_case_toml("HL20_Static_24"))
        shots_path = REPO_ROOT / str(cfg_static.simulation_extra["shots_json"])
        if tol_override is None:
            tol_override = float(cfg_static.simulation_extra["tol_override"])
    shots = json.loads(shots_path.read_text(encoding="utf-8"))
    in_keys = (
        "ALP_UNLIM", "BETA", "XMACH", "PB", "QB", "RB", "VRW", "H_rwy",
        "DBFUL", "DBFUR", "DBFLL", "DBFLR", "DWFL", "DWFR", "DRUD", "DLG",
    )
    out_keys = ("CL", "CD", "CY", "CR", "CM", "CN")
    rows = []
    max_err = 0.0
    max_ratio = 0.0
    max_err_by_coeff = {k: 0.0 for k in out_keys}
    all_pass = True
    for sh in shots:
        inp = [sh["inputs"][k] for k in in_keys]
        out = model.eval_raw(*inp)
        errs = {}
        for i, k in enumerate(out_keys):
            e = abs(float(out[i]) - sh["outputs"][k])
            tol = float(tol_override) if tol_override is not None else float(sh["tol"][k])
            errs[k] = e
            max_err = max(max_err, e)
            max_err_by_coeff[k] = max(max_err_by_coeff[k], e)
            max_ratio = max(max_ratio, e / tol)
            if e > tol:
                all_pass = False
        rows.append({"index": sh["index"], "name": sh["name"], "max_err": max(errs.values()), "errs": errs})
    return {
        "n_shots": len(shots),
        "n_checks": len(shots) * 6,
        "max_err": max_err,
        "max_err_by_coeff": max_err_by_coeff,
        "max_tol_ratio": max_ratio,
        "all_pass": all_pass,
        "rows": rows,
    }


def _simulate_rk4(
    plant: CPlant,
    aero: HL20AeroModel,
    p_vec: np.ndarray,
    x0: np.ndarray,
    t_end: float,
    dt: float,
    ctrl_fn: Any,
    sample_every: int = 1,
    stop_mach: float | None = None,
    stop_alt_m: float | None = None,
) -> dict[str, np.ndarray]:
    """Fixed-step RK4 integration coupling `unified_hl20` and `libhl20_aero.so`."""
    slot_cl = plant.p_slot("CL_hl20_in")
    y_alpha = plant.y_slot("alpha_deg")
    y_beta = plant.y_slot("beta_deg")
    y_mach = plant.y_slot("mach")
    y_tas = plant.y_slot("tas_m_s")
    y_alt = plant.y_slot("alt_m")
    y_qbar = plant.y_slot("qbar_Pa")
    y_rpy = plant.y_slot("euler_rpy_deg")

    p_work = p_vec.copy()
    p_ptr = plant.dptr(p_work)
    dx_buf = np.zeros(plant.n_state, dtype=np.float64)
    dx_ptr = plant.dptr(dx_buf)

    def eval_rhs(t_s: float, x_s: np.ndarray, ctrl_deg: np.ndarray) -> np.ndarray:
        y = plant.refresh_ptr(t_s, x_s, p_ptr)
        coeffs = aero.eval_si(
            alpha_deg=float(y[y_alpha]),
            beta_deg=float(y[y_beta]),
            mach=float(y[y_mach]),
            omega_b_rad_s=x_s[10:13],
            tas_m_s=float(y[y_tas]),
            alt_m=float(y[y_alt]),
            controls_deg=ctrl_deg,
        )
        p_work[slot_cl : slot_cl + 6] = coeffs
        plant.rhs_into_ptr(t_s, x_s, p_ptr, dx_ptr)
        return dx_buf.copy()

    n_steps = int(round(t_end / dt))
    x = x0.copy()
    t = 0.0
    ts, alts, machs, tass, alphas, betas, thetas, phis, qs, qbars, des, dbfus = (
        [], [], [], [], [], [], [], [], [], [], [], []
    )
    ctrl_cur = np.zeros(8, dtype=np.float64)

    for k in range(n_steps + 1):
        y = plant.refresh_ptr(t, x, p_ptr)
        alpha_d = float(y[y_alpha])
        beta_d = float(y[y_beta])
        mach_v = float(y[y_mach])
        tas_v = float(y[y_tas])
        alt_v = float(y[y_alt])
        qbar_v = float(y[y_qbar])
        phi_d = float(y[y_rpy])
        theta_d = float(y[y_rpy + 1])

        if k % sample_every == 0:
            ts.append(t)
            alts.append(alt_v)
            machs.append(mach_v)
            tass.append(tas_v)
            alphas.append(alpha_d)
            betas.append(beta_d)
            thetas.append(theta_d)
            phis.append(phi_d)
            qs.append(math.degrees(float(x[11])))
            qbars.append(qbar_v)
            des.append(float(ctrl_cur[4]))
            dbfus.append(float(ctrl_cur[0]))

        if k == n_steps:
            break
        if stop_mach is not None and mach_v <= stop_mach:
            break
        if stop_alt_m is not None and alt_v <= stop_alt_m:
            break

        ctrl_cur = ctrl_fn(t, alpha_d, beta_d, float(x[10]), float(x[11]), float(x[12]), mach_v, qbar_v, alt_v, dt)
        k1 = eval_rhs(t, x, ctrl_cur)
        k2 = eval_rhs(t + 0.5 * dt, x + 0.5 * dt * k1, ctrl_cur)
        k3 = eval_rhs(t + 0.5 * dt, x + 0.5 * dt * k2, ctrl_cur)
        k4 = eval_rhs(t + dt, x + dt * k3, ctrl_cur)
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        x[6:10] /= np.linalg.norm(x[6:10])
        t += dt

    return {
        "t": np.array(ts),
        "alt_m": np.array(alts),
        "mach": np.array(machs),
        "tas_m_s": np.array(tass),
        "alpha_deg": np.array(alphas),
        "beta_deg": np.array(betas),
        "theta_deg": np.array(thetas),
        "phi_deg": np.array(phis),
        "q_deg_s": np.array(qs),
        "qbar_pa": np.array(qbars),
        "de_deg": np.array(des),
        "dbfu_deg": np.array(dbfus),
    }


def run_all_hl20(out_dir: Path | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    target = out_dir or DEFAULT_OUT_DIR
    target.mkdir(parents=True, exist_ok=True)

    vp = load_hl20_params()
    aero = HL20AeroModel()
    plant = CPlant.from_build("unified_hl20")
    p_vec = make_hl20_plant_params(plant, vp, earth_omega=0.0)

    # 1) Gate 1: All 24 NASA staticShots
    static_res = run_static_shots(aero)

    # 2) Trim envelope across subsonic, transonic, supersonic Mach numbers (from TOML configs)
    trim_specs: list[tuple[float, float | None, float | None]] = []
    for trim_id in ("HL20_Trim_Subsonic", "HL20_Trim_Supersonic"):
        tcfg = load_case_config(find_case_toml(trim_id))
        tsim = tcfg.simulation_extra
        mach_pts = tsim["mach_points"]
        alt_pts = tsim.get("alt_m_points", [-1.0] * len(mach_pts))
        alpha_pts = tsim.get("alpha_deg", [-1.0] * len(mach_pts))
        for m_val, h_val, a_val in zip(mach_pts, alt_pts, alpha_pts):
            trim_specs.append((
                float(m_val),
                None if float(h_val) < 0.0 else float(h_val),
                None if float(a_val) < 0.0 else float(a_val),
            ))
    trim_rows = []
    trim_by_m = {}
    for m_val, h_val, a_val in trim_specs:
        tr = solve_hl20_trim(plant, aero, mach=m_val, alt_m=h_val, alpha_deg=a_val, vp=vp)
        trim_by_m[m_val] = tr
        trim_rows.append(
            {
                "mach": tr.mach,
                "alt_m": tr.alt_m,
                "tas_m_s": tr.tas_m_s,
                "qbar_pa": tr.qbar_pa,
                "alpha_deg": tr.alpha_deg,
                "gamma_deg": tr.gamma_deg,
                "de_deg": tr.de_deg,
                "dbfu_deg": tr.dbfu_deg,
                "CL": tr.CL,
                "CD": tr.CD,
                "CM_cm": tr.CM_cm,
                "L_over_D": tr.L_over_D,
                "qdot_rad_s2": tr.qdot_rad_s2,
                "residual_norm": tr.residual_norm,
            }
        )

    # 3) Closed-loop TM-107580 Appendix F style pitch-pulse dynamic checks (from TOML config)
    pcfg = load_case_config(find_case_toml("HL20_Pitch_Pulse"))
    psim = pcfg.simulation_extra
    p_start = float(psim["pulse_start_s"])
    p_end = p_start + float(psim["pulse_dur_s"])
    p_dt = float(psim["dt_s"])
    p_sample = int(psim.get("sample_every", 2))
    pulse_results = {}
    for m_val, stick_sign in zip(psim["mach_cases"], psim["stick_signs"]):
        m_f = float(m_val)
        sign_f = float(stick_sign)
        tr = trim_by_m[m_f]
        fcs = HL20FlightControlSystem(tr.controls_deg, tr.alpha_deg, tr.qbar_pa)

        def make_pulse_cb(fcs_obj: HL20FlightControlSystem, sign: float):
            def _cb(t_s, a_d, b_d, p_r, q_r, r_r, mach_v, qbar_v, alt_v, dt_s):
                stick = sign * 1.0 if p_start <= t_s < p_end else 0.0
                return fcs_obj.update(a_d, b_d, p_r, q_r, r_r, mach_v, qbar_v, stick, 0.0, 0.0, 0.0, dt_s)
            return _cb

        hist = _simulate_rk4(plant, aero, p_vec, tr.x0, t_end=pcfg.t_end_s, dt=p_dt, ctrl_fn=make_pulse_cb(fcs, sign_f), sample_every=p_sample)
        key = f"M{str(m_f).replace('.', 'p')}"
        np.savez(target / f"hl20_pulse_{key}.npz", **hist)
        pulse_results[key] = {
            "mach0": m_f,
            "alt0_m": tr.alt_m,
            "stick_sign": sign_f,
            "alpha0_deg": float(hist["alpha_deg"][0]),
            "alpha_peak_deg": float(hist["alpha_deg"][np.argmax(np.abs(hist["alpha_deg"] - hist["alpha_deg"][0]))]),
            "alpha_end_deg": float(hist["alpha_deg"][-1]),
            "q_peak_deg_s": float(hist["q_deg_s"][np.argmax(np.abs(hist["q_deg_s"]))]),
            "q_end_deg_s": float(hist["q_deg_s"][-1]),
            "max_abs_alpha_deg": float(np.max(np.abs(hist["alpha_deg"]))),
            "all_finite": bool(all(np.all(np.isfinite(v)) for v in hist.values())),
        }

    # 4) Full supersonic-to-subsonic atmospheric glide with trim-scheduled FCS (from TOML config)
    gcfg = load_case_config(find_case_toml("HL20_Entry_Glide"))
    gsim = gcfg.simulation_extra
    sched_m = np.array([r["mach"] for r in trim_rows], dtype=np.float64)
    sched_a = np.array([r["alpha_deg"] for r in trim_rows], dtype=np.float64)
    sched_de = np.array([r["de_deg"] for r in trim_rows], dtype=np.float64)
    sched_dbu = np.array([r["dbfu_deg"] for r in trim_rows], dtype=np.float64)

    tr4 = trim_by_m[float(gsim["mach_start"])]
    fcs_glide = HL20FlightControlSystem(tr4.controls_deg, tr4.alpha_deg, tr4.qbar_pa)

    def glide_cb(t_s, a_d, b_d, p_r, q_r, r_r, mach_v, qbar_v, alt_v, dt_s):
        fcs_glide.alpha_trim_deg = float(np.interp(mach_v, sched_m, sched_a))
        fcs_glide.de_trim = float(np.interp(mach_v, sched_m, sched_de))
        fcs_glide.dbfu_trim = float(np.interp(mach_v, sched_m, sched_dbu))
        return fcs_glide.update(a_d, b_d, p_r, q_r, r_r, mach_v, qbar_v, 0.0, 0.0, 0.0, 0.0, dt_s)

    glide_hist = _simulate_rk4(
        plant,
        aero,
        p_vec,
        tr4.x0,
        t_end=gcfg.t_end_s,
        dt=float(gsim["dt_s"]),
        ctrl_fn=glide_cb,
        sample_every=int(gsim.get("sample_every", 10)),
        stop_mach=float(gsim["mach_stop"]),
        stop_alt_m=float(gsim.get("stop_alt_m", 300.0)),
    )
    np.savez(target / "hl20_entry_glide.npz", **glide_hist)

    # 5) TM-107580 Appendix F Trim Cases 0, 2, and 4 (pure NASA validation, no Dyad dependency)
    appf_res = run_all_appf_overlays(fig_dir=None)

    summary = {
        "static_shots": static_res,
        "trim_envelope": trim_rows,
        "pitch_pulses": pulse_results,
        "appf_overlays": appf_res,
        "entry_glide": {
            "t_end_s": float(glide_hist["t"][-1]),
            "mach_start": float(glide_hist["mach"][0]),
            "mach_end": float(glide_hist["mach"][-1]),
            "alt_start_m": float(glide_hist["alt_m"][0]),
            "alt_end_m": float(glide_hist["alt_m"][-1]),
            "max_qbar_pa": float(np.max(glide_hist["qbar_pa"])),
            "max_alpha_deg": float(np.max(glide_hist["alpha_deg"])),
            "min_alpha_deg": float(np.min(glide_hist["alpha_deg"])),
            "all_finite": bool(all(np.all(np.isfinite(v)) for v in glide_hist.values())),
        },
        "wall_s": time.perf_counter() - t0,
    }
    (target / "hl20_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    s = run_all_hl20()
    print(f"Static shots: {s['static_shots']['n_checks']} checks, pass={s['static_shots']['all_pass']}, max_err={s['static_shots']['max_err']:.3e}")
    print("Trim envelope:")
    for r in s["trim_envelope"]:
        print(f"  M={r['mach']:4.2f} h={r['alt_m']:7.0f}m a={r['alpha_deg']:5.2f}deg de={r['de_deg']:6.2f}deg gam={r['gamma_deg']:6.2f}deg L/D={r['L_over_D']:4.2f} qdot={r['qdot_rad_s2']:+.2e} res={r['residual_norm']:.2e}")
    print("Pitch pulses:", json.dumps(s["pitch_pulses"], indent=2))
    print("Entry glide:", json.dumps(s["entry_glide"], indent=2))
    print(f"Total wall time: {s['wall_s']:.2f}s")
