#!/usr/bin/env python3
"""Run NESC Cases 1, 2, 6, 9, and 17 using compiled Rumoca c-ode plants and external zero-delay control."""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from c_plant_wrapper import CPlant
from controller import FlightPhase, StagingController
from ic_builder import FT2M, LBF2N, SLUG2KG, build_eci_ic

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = REPO_ROOT / "build"
RESULTS_DIR = REPO_ROOT / "results"

RAD2DEG = 180.0 / math.pi
PA2PSF = (FT2M * FT2M) / LBF2N
RHO2SLUGFT3 = (FT2M * FT2M * FT2M) / SLUG2KG
NM2FTLBF = 1.0 / (LBF2N * FT2M)


def _load_plant(short: str, prefix_file: str) -> CPlant:
    return CPlant(
        BUILD_DIR / f"lib{short}_plant.so",
        BUILD_DIR / f"c_{short}" / f"{prefix_file}_ode.h",
    )


def _write_csv(path: Path, t_arr: np.ndarray, x_arr: np.ndarray, p_list: list[np.ndarray], plant: CPlant, is_rocket: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    y_slots = {
        k: plant.y_slot(k)
        for k in [
            "r_ecef", "v_ned", "lat_deg", "lon_deg", "alt_m",
            "local_grav_m_s2", "euler_rpy_deg",
            "T_K", "P_Pa", "rho_kg_m3", "a_sound_m_s", "mach", "qbar_Pa", "F_aero_b",
        ]
    }
    if is_rocket:
        y_slots["M_aero_cm_b"] = plant.y_slot("M_aero_cm_b")
    else:
        y_slots["M_aero_b"] = plant.y_slot("M_aero_b")

    headers = [
        "time",
        "eiPosition_ft_X", "eiPosition_ft_Y", "eiPosition_ft_Z",
        "gePosition_ft_X", "gePosition_ft_Y", "gePosition_ft_Z",
        "eiVelocity_ft_s_X", "eiVelocity_ft_s_Y", "eiVelocity_ft_s_Z",
        "feVelocity_ft_s_X", "feVelocity_ft_s_Y", "feVelocity_ft_s_Z",
        "altitudeMsl_ft", "longitude_deg", "latitude_deg", "localGravity_ft_s2",
        "eulerAngle_deg_Yaw", "eulerAngle_deg_Pitch", "eulerAngle_deg_Roll",
        "bodyAngularRateWrtEi_deg_s_Roll", "bodyAngularRateWrtEi_deg_s_Pitch", "bodyAngularRateWrtEi_deg_s_Yaw",
        "speedOfSound_ft_s", "airDensity_slug_ft3", "ambientPressure_lbf_ft2", "ambientTemperature_dgR",
        "aero_bodyForce_lbf_X", "aero_bodyForce_lbf_Y", "aero_bodyForce_lbf_Z",
        "aero_bodyMoment_ftlbf_L", "aero_bodyMoment_ftlbf_M", "aero_bodyMoment_ftlbf_N",
        "mach", "dynamicPressure_lbf_ft2",
    ]
    if is_rocket:
        headers.append("mass_kg")

    with path.open("w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(headers)
        for ti, xi, pi in zip(t_arr, x_arr, p_list):
            y = plant.refresh(float(ti), xi, pi)
            re = y[y_slots["r_ecef"] : y_slots["r_ecef"] + 3] / FT2M
            vn = y[y_slots["v_ned"] : y_slots["v_ned"] + 3] / FT2M
            eul = y[y_slots["euler_rpy_deg"] : y_slots["euler_rpy_deg"] + 3]
            fa = y[y_slots["F_aero_b"] : y_slots["F_aero_b"] + 3] / LBF2N
            if is_rocket:
                ma = y[y_slots["M_aero_cm_b"] : y_slots["M_aero_cm_b"] + 3] * NM2FTLBF
            else:
                ma = y[y_slots["M_aero_b"] : y_slots["M_aero_b"] + 3] * NM2FTLBF
            row = [
                f"{ti:.6f}",
                xi[0] / FT2M, xi[1] / FT2M, xi[2] / FT2M,
                re[0], re[1], re[2],
                xi[3] / FT2M, xi[4] / FT2M, xi[5] / FT2M,
                vn[0], vn[1], vn[2],
                y[y_slots["alt_m"]] / FT2M, y[y_slots["lon_deg"]], y[y_slots["lat_deg"]],
                y[y_slots["local_grav_m_s2"]] / FT2M,
                eul[2], eul[1], eul[0],
                xi[10] * RAD2DEG, xi[11] * RAD2DEG, xi[12] * RAD2DEG,
                y[y_slots["a_sound_m_s"]] / FT2M,
                y[y_slots["rho_kg_m3"]] * RHO2SLUGFT3,
                y[y_slots["P_Pa"]] * PA2PSF,
                y[y_slots["T_K"]] * 1.8,
                fa[0], fa[1], fa[2],
                ma[0], ma[1], ma[2],
                y[y_slots["mach"]],
                y[y_slots["qbar_Pa"]] * PA2PSF,
            ]
            if is_rocket:
                row.append(xi[13])
            w.writerow(row)


PASSIVE_CASES = [
    "Atmos_01", "Atmos_02", "Atmos_03", "Atmos_04", "Atmos_05",
    "Atmos_06", "Atmos_07", "Atmos_08", "Atmos_09", "Atmos_10",
]


def run_passive_case(case_id: str) -> dict[str, Any]:
    if case_id == "Atmos_01":
        plant = _load_plant("sphere", "RocketSim_Plant_PassiveSphere6DOF")
        r0, v0, q0, w0 = build_eci_ic(0.0, 0.0, 30000.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (-0.004178073, 0.0, 0.0))
        params = dict(CD=0.0, r_start=r0, v_start=v0, q_start=q0, omega_start=w0)
        t_end, dt_out = 30.0, 0.01
    elif case_id == "Atmos_02":
        plant = _load_plant("brick", "RocketSim_Plant_PassiveBrick6DOF")
        r0, v0, q0, w0 = build_eci_ic(0.0, 0.0, 30000.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (9.995821927, 20.0, 30.0))
        params = dict(CD=0.0, r_start=r0, v_start=v0, q_start=q0, omega_start=w0)
        t_end, dt_out = 30.0, 0.01
    elif case_id == "Atmos_03":
        plant = _load_plant("brick", "RocketSim_Plant_PassiveBrick6DOF")
        r0, v0, q0, w0 = build_eci_ic(0.0, 0.0, 30000.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (9.995821927, 20.0, 30.0))
        params = dict(CD=0.0, Clp=-1.0, Cmq=-1.0, Cnr=-1.0, r_start=r0, v_start=v0, q_start=q0, omega_start=w0)
        t_end, dt_out = 30.0, 0.01
    elif case_id == "Atmos_04":
        plant = _load_plant("sphere", "RocketSim_Plant_PassiveSphere6DOF")
        r0, v0, q0, w0 = build_eci_ic(
            0.0, 0.0, 30000.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (10.0, 20.0, 30.0),
            spherical_earth=True, rotating_earth=False,
        )
        params = dict(
            CD=0.1, use_spherical_earth=1.0, earth_omega=0.0, gravity_j2_scale=0.0,
            r_start=r0, v_start=v0, q_start=q0, omega_start=w0,
        )
        t_end, dt_out = 30.0, 0.01
    elif case_id == "Atmos_05":
        plant = _load_plant("sphere", "RocketSim_Plant_PassiveSphere6DOF")
        r0, v0, q0, w0 = build_eci_ic(
            0.0, 0.0, 30000.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (9.995821927, 20.0, 30.0),
            spherical_earth=True, rotating_earth=True,
        )
        params = dict(
            CD=0.1, use_spherical_earth=1.0, gravity_j2_scale=0.0,
            r_start=r0, v_start=v0, q_start=q0, omega_start=w0,
        )
        t_end, dt_out = 30.0, 0.01
    elif case_id == "Atmos_06":
        plant = _load_plant("sphere", "RocketSim_Plant_PassiveSphere6DOF")
        r0, v0, q0, w0 = build_eci_ic(0.0, 0.0, 30000.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (-0.004178073, 0.0, 0.0))
        params = dict(CD=0.1, r_start=r0, v_start=v0, q_start=q0, omega_start=w0)
        t_end, dt_out = 30.0, 0.01
    elif case_id == "Atmos_09":
        plant = _load_plant("sphere", "RocketSim_Plant_PassiveSphere6DOF")
        r0, v0, q0, w0 = build_eci_ic(0.0, 0.0, 0.0, (0.0, 1000.0, -1000.0), (0.0, 0.0, 90.0), (0.0, 0.0, 0.0))
        params = dict(CD=0.1, r_start=r0, v_start=v0, q_start=q0, omega_start=w0)
        t_end, dt_out = 30.0, 0.01
    elif case_id in ("Atmos_07", "Atmos_08", "Atmos_10"):
        plant = _load_plant("sphere", "RocketSim_Plant_PassiveSphere6DOF")
        v_ned0 = (1000.0, 0.0, -1000.0) if case_id == "Atmos_10" else (0.0, 0.0, 0.0)
        w_ecef0 = (0.0, 0.0, 0.0) if case_id == "Atmos_10" else (-0.004178073, 0.0, 0.0)
        r0, v0, q0, w0 = build_eci_ic(0.0, 0.0, 0.0 if case_id == "Atmos_10" else 30000.0, v_ned0, (0.0, 0.0, 0.0), w_ecef0)
        params = dict(CD=0.1, r_start=r0, v_start=v0, q_start=q0, omega_start=w0)
        ft = 0.3048
        if case_id == "Atmos_07":
            params["wind_e0_mps"] = 20.0 * ft
        elif case_id == "Atmos_08":
            params["wind_e0_mps"] = -20.0 * ft
            params["wind_e_slope"] = 0.003
        t_end, dt_out = 30.0, 0.01
    else:
        raise ValueError(f"Unknown passive case {case_id}")

    p = plant.make_params(params)
    x0 = np.concatenate([r0, v0, q0, w0])
    t_eval = np.round(np.arange(0.0, t_end + 0.5 * dt_out, dt_out), 6)
    t_wall0 = time.perf_counter()
    sol = solve_ivp(
        lambda t, x: plant.rhs(t, x, p),
        (0.0, t_end),
        x0,
        method="DOP853",
        t_eval=t_eval,
        rtol=1e-12,
        atol=1e-12,
    )
    solve_s = time.perf_counter() - t_wall0
    if not sol.success:
        raise RuntimeError(f"{case_id} integration failed: {sol.message}")
    out_csv = RESULTS_DIR / f"{case_id.lower()}_rumoca.csv"
    _write_csv(out_csv, sol.t, sol.y.T, [p] * sol.t.size, plant, is_rocket=False)
    total_s = time.perf_counter() - t_wall0
    print(
        f"[ok] {case_id}: {sol.t.size} rows, solve={solve_s*1000:.1f} ms "
        f"({t_end/solve_s:.0f}x RT), total={total_s*1000:.1f} ms -> {out_csv.relative_to(REPO_ROOT)}"
    )
    return {
        "case": case_id,
        "csv": out_csv,
        "sim_duration_s": t_end,
        "solve_ms": solve_s * 1000.0,
        "total_ms": total_s * 1000.0,
        "solve_rtf": t_end / solve_s,
    }


def run_case17(k_jet: float = 0.5, out_name: str = "case17_rumoca.csv", dt_out: float = 0.01) -> dict[str, Any]:
    plant = _load_plant("rocket", "RocketSim_Plant_RocketPlant6DOF")
    r0, v0, q0, w0 = build_eci_ic(
        0.0, 0.0, 0.0,
        (0.0, 0.0, -0.32808399),
        (0.0, 55.22, 90.0),
        (0.0, 0.0, 0.0),
    )
    m0 = 314000.0
    p_base = plant.make_params(dict(
        r_start=r0, v_start=v0, q_start=q0, omega_start=w0,
        m_start=m0, k_jet=k_jet, qnorm_gain=1.0, use_smooth_aero=0.0,
    ))
    cmd_slots = {
        k: plant.p_slot(k)
        for k in [
            "stage1_cmd", "stage2_cmd", "staged_cmd",
            "F_ctrl_bx", "F_ctrl_by", "F_ctrl_bz",
            "M_ctrl_bx", "M_ctrl_by", "M_ctrl_bz",
        ]
    }
    ctrl = StagingController()
    t_end = 200.0
    t_grid = np.round(np.arange(0.0, t_end + 0.5 * dt_out, dt_out), 6)

    t_cur = 0.0
    x_cur = np.concatenate([r0, v0, q0, w0, [m0]])

    ts_out: list[np.ndarray] = []
    xs_out: list[np.ndarray] = []
    ps_out: list[np.ndarray] = []

    t_wall0 = time.perf_counter()
    solve_s = 0.0
    while t_cur < t_end - 1e-13:
        cmd = ctrl.command(t_cur, x_cur)
        p_phase = ctrl.apply_to_params(p_base, cmd_slots, cmd)

        if ctrl.phase == FlightPhase.ORBIT:
            t_seg_end = t_end
            events = None
        else:
            t_seg_end = t_end
            def ev(t: float, x: np.ndarray, _c: StagingController = ctrl) -> float:
                return _c.event_fn(t, x, m_idx=13)
            ev.terminal = True  # type: ignore[attr-defined]
            ev.direction = -1.0  # type: ignore[attr-defined]
            events = ev

        ts0 = time.perf_counter()
        sol = solve_ivp(
            lambda t, x, _p=p_phase: plant.rhs(t, x, _p),
            (t_cur, t_seg_end),
            x_cur,
            method="DOP853",
            events=events,
            dense_output=True,
            rtol=1e-12,
            atol=1e-12,
            max_step=0.25,
        )
        solve_s += time.perf_counter() - ts0
        if not sol.success:
            raise RuntimeError(f"Case 17 phase {ctrl.phase} failed: {sol.message}")

        t_hit = float(sol.t[-1])
        mask = (t_grid >= t_cur - 1e-12) & (t_grid < t_hit - 1e-12)
        if t_hit >= t_end - 1e-12:
            mask = t_grid >= t_cur - 1e-12
        # Avoid duplicate timestamp at exact phase boundary
        if ts_out and mask.any() and t_grid[mask][0] <= ts_out[-1][-1] + 1e-12:
            mask[np.argmax(mask)] = False
        t_sel = t_grid[mask]
        if t_sel.size > 0:
            x_sel = sol.sol(t_sel).T
            ts_out.append(t_sel)
            xs_out.append(x_sel)
            ps_out.extend([p_phase] * t_sel.size)

        x_hit = sol.y[:, -1].copy()
        if ctrl.phase != FlightPhase.ORBIT and sol.t_events and len(sol.t_events[0]) > 0:
            t_cur = float(sol.t_events[0][0])
            x_cur = ctrl.transition(t_cur, x_hit, m_idx=13)
        else:
            t_cur = t_hit
            x_cur = x_hit

    t_all = np.concatenate(ts_out)
    x_all = np.vstack(xs_out)
    out_csv = RESULTS_DIR / out_name
    _write_csv(out_csv, t_all, x_all, ps_out, plant, is_rocket=True)
    total_s = time.perf_counter() - t_wall0
    print(
        f"[ok] Case 17 (k_jet={k_jet}): t_bo1={ctrl.t_bo1:.9f} s, "
        f"t_stage={ctrl.t_stage:.9f} s, t_bo2={ctrl.t_bo2:.9f} s, "
        f"solve={solve_s*1000:.1f} ms ({t_end/solve_s:.0f}x RT), total={total_s*1000:.1f} ms "
        f"-> {out_csv.relative_to(REPO_ROOT)}"
    )
    return {
        "case": "Atmos_17",
        "csv": out_csv,
        "sim_duration_s": t_end,
        "solve_ms": solve_s * 1000.0,
        "total_ms": total_s * 1000.0,
        "solve_rtf": t_end / solve_s,
        "t_bo1": ctrl.t_bo1,
        "t_stage": ctrl.t_stage,
        "t_bo2": ctrl.t_bo2,
        "x_end": x_all[-1],
    }


def main() -> None:
    timings: dict[str, Any] = {}
    for cid in PASSIVE_CASES:
        res = run_passive_case(cid)
        timings[cid] = {
            "sim_duration_s": res["sim_duration_s"],
            "solve_ms": res["solve_ms"],
            "total_ms": res["total_ms"],
            "solve_rtf": res["solve_rtf"],
        }
    c17 = run_case17(k_jet=0.5, out_name="case17_rumoca.csv")
    timings["Atmos_17"] = {
        "sim_duration_s": c17["sim_duration_s"],
        "solve_ms": c17["solve_ms"],
        "total_ms": c17["total_ms"],
        "solve_rtf": c17["solve_rtf"],
    }
    timings_path = RESULTS_DIR / "sim_timings.json"
    timings_path.parent.mkdir(parents=True, exist_ok=True)
    timings_path.write_text(json.dumps(timings, indent=2) + "\n")


if __name__ == "__main__":
    main()
