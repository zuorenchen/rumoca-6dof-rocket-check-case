#!/usr/bin/env python3
"""Run all 37 NASA NESC 2015 check-cases (Atmos 01-10, Atmos 17, and Orbit 02-11)
using compiled Rumoca c-ode plants and external zero-delay staging control.
"""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from controller.staging import FlightPhase, StagingController
from sim.py.ic_builder import FT2M, LBF2N, RE_WGS84, SLUG2KG, build_eci_ic, build_orbital_ic
from sim.py.plant_wrapper import CPlant
from validation.nesc.metrics import PASSIVE_CASE_IDS

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = REPO_ROOT / "results"

RAD2DEG = 180.0 / math.pi
PA2PSF = (FT2M * FT2M) / LBF2N
RHO2SLUGFT3 = (FT2M * FT2M * FT2M) / SLUG2KG
NM2FTLBF = 1.0 / (LBF2N * FT2M)

# Reference J2000 ECI orbits (NASA Vol. II Tables 45-46)
ORB_CIRC = (
    (-4292653.41, 955168.47, 5139356.57),
    (109.649663, -7527.726490, 1484.521489),
)
ORB_ELLIP = (
    (-4315967.74, 960356.20, 5167269.53),
    (129.091037, -7491.513855, 1452.515654),
)

# Reference spacecraft inertia & geometry (Orbital_models.zip, Vol. II Sec. B.1)
VEHICLES: dict[str, dict[str, float]] = {
    "ISS": {
        "mass_kg": 400000.0, "Ixx": 1.02e8, "Iyy": 0.91e8, "Izz": 1.64e8,
        "Ixy": 6.96e6, "Iyz": -5.90e5, "Izx": 5.48e6, "S_ref_m2": 1400.0,
    },
    "SPHERE": {
        "mass_kg": 1.0, "Ixx": 2.0 / (5.0 * math.pi), "Iyy": 2.0 / (5.0 * math.pi), "Izz": 2.0 / (5.0 * math.pi),
        "Ixy": 0.0, "Iyz": 0.0, "Izx": 0.0, "S_ref_m2": 1.0,
    },
    "CYLINDER": {
        "mass_kg": 1000.0, "Ixx": 500.0, "Iyy": 12250.0, "Izz": 12250.0,
        "Ixy": 0.0, "Iyz": 0.0, "Izx": 0.0, "S_ref_m2": 1.0,
    },
}


@dataclass(frozen=True)
class OrbitalCaseSpec:
    id: str
    veh: str = "ISS"
    orb: tuple[tuple[float, float, float], tuple[float, float, float]] = ORB_CIRC
    grav: float = 0.0
    atmos: float = 2.0
    f107: float = 128.8
    ap: float = 15.7
    CD: float = 0.0
    tb: float = 0.0
    gg: float = 0.0
    att: tuple[float, float, float] = (0.0, -11.6, 0.0)
    order: str = "321"
    rmode: str = "zero_lvlh"
    extra: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pulse: tuple[float, float, dict[str, float]] | None = None


# All 26 NASA NESC orbital check-cases (duration 28800 s, dt_out 60 s = 481 rows)
ORBITAL_CASES: list[OrbitalCaseSpec] = [
    OrbitalCaseSpec("Orbit_02"),
    OrbitalCaseSpec("Orbit_03A", grav=4.0),
    OrbitalCaseSpec("Orbit_03B", grav=8.0),
    OrbitalCaseSpec("Orbit_04", tb=1.0),
    OrbitalCaseSpec("Orbit_05A", orb=ORB_ELLIP, f107=70.0, ap=0.0),
    OrbitalCaseSpec("Orbit_05B", orb=ORB_ELLIP),
    OrbitalCaseSpec("Orbit_05C", orb=ORB_ELLIP, f107=250.0, ap=25.0),
    OrbitalCaseSpec("Orbit_06A", veh="SPHERE", orb=ORB_ELLIP, atmos=1.0, CD=0.02),
    OrbitalCaseSpec("Orbit_06B", veh="SPHERE", orb=ORB_ELLIP, CD=0.02),
    OrbitalCaseSpec("Orbit_06C", veh="CYLINDER", att=(0.0, 0.0, 0.0), pulse=(1000.0, 1093.0, {"F_ctrl_by": -29000.0})),
    OrbitalCaseSpec("Orbit_06D", veh="CYLINDER", att=(0.0, 0.0, 0.0), pulse=(1000.0, 1048.0, {"F_ctrl_bx": 66400.0})),
    OrbitalCaseSpec("Orbit_07A", veh="SPHERE", orb=ORB_ELLIP, grav=4.0, tb=1.0),
    OrbitalCaseSpec("Orbit_07B", veh="SPHERE", orb=ORB_ELLIP, grav=8.0, tb=1.0),
    OrbitalCaseSpec("Orbit_07C", veh="SPHERE", orb=ORB_ELLIP, grav=4.0, CD=0.02, tb=1.0),
    OrbitalCaseSpec("Orbit_07D", veh="SPHERE", orb=ORB_ELLIP, grav=8.0, CD=0.02, tb=1.0),
    OrbitalCaseSpec("Orbit_08A", atmos=0.0, rmode="zero_inertial"),
    OrbitalCaseSpec("Orbit_08B", atmos=0.0),
    OrbitalCaseSpec("Orbit_09A", atmos=0.0, rmode="zero_inertial", pulse=(1000.0, 2000.0, {"M_ctrl_bx": 10.0})),
    OrbitalCaseSpec("Orbit_09B", atmos=0.0, pulse=(1000.0, 2000.0, {"M_ctrl_bx": 10.0})),
    OrbitalCaseSpec("Orbit_09C", atmos=0.0, rmode="zero_inertial", pulse=(1000.0, 2000.0, {"F_ctrl_bx": 10.0, "M_ctrl_bx": 10.0})),
    OrbitalCaseSpec("Orbit_09D", atmos=0.0, pulse=(1000.0, 2000.0, {"F_ctrl_bx": 10.0, "M_ctrl_bx": 10.0})),
    OrbitalCaseSpec("Orbit_10A", veh="CYLINDER", gg=1.0, att=(0.0, 85.0, 1.0), order="231"),
    OrbitalCaseSpec("Orbit_10B", veh="CYLINDER", gg=1.0, att=(0.0, 85.0, 1.0), order="231", extra=(0.0, 0.01, 0.0)),
    OrbitalCaseSpec("Orbit_10C", veh="CYLINDER", orb=ORB_ELLIP, gg=1.0, att=(0.0, 85.0, 1.0), order="231"),
    OrbitalCaseSpec("Orbit_10D", veh="CYLINDER", orb=ORB_ELLIP, gg=1.0, att=(0.0, 85.0, 1.0), order="231", extra=(0.0, 0.01, 0.0)),
    OrbitalCaseSpec("Orbit_11", orb=ORB_ELLIP, grav=8.0, CD=2.0, tb=1.0, gg=1.0),
]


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


def _write_orbital_csv(path: Path, t_arr: np.ndarray, x_arr: np.ndarray, p_list: list[np.ndarray], plant: CPlant) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    y_slots = {
        k: plant.y_slot(k)
        for k in [
            "r_ecef", "alt_m", "euler_lvlh_rad", "T_K", "rho_kg_m3", "g_earth_eci", "g_3b_eci",
        ]
    }
    headers = [
        "time",
        "gePosition_m_X", "gePosition_m_Y", "gePosition_m_Z",
        "eiPosition_m_X", "eiPosition_m_Y", "eiPosition_m_Z",
        "eiVelocity_m_s_X", "eiVelocity_m_s_Y", "eiVelocity_m_s_Z",
        "eulerAngle_rad_Roll", "eulerAngle_rad_Pitch", "eulerAngle_rad_Yaw",
        "bodyAngularRateWrtEi_rad_s_Roll", "bodyAngularRateWrtEi_rad_s_Pitch", "bodyAngularRateWrtEi_rad_s_Yaw",
        "altitudeMsl_m", "airDensity_kg_m3", "ambientTemperature_dgK",
        "eiGravitation_m_s2_X", "eiGravitation_m_s2_Y", "eiGravitation_m_s2_Z",
    ]
    with path.open("w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(headers)
        for ti, xi, pi in zip(t_arr, x_arr, p_list):
            y = plant.refresh(float(ti), xi, pi)
            re = y[y_slots["r_ecef"] : y_slots["r_ecef"] + 3]
            eul = y[y_slots["euler_lvlh_rad"] : y_slots["euler_lvlh_rad"] + 3]
            ge = y[y_slots["g_earth_eci"] : y_slots["g_earth_eci"] + 3]
            w.writerow([
                f"{ti:.6f}",
                re[0], re[1], re[2],
                xi[0], xi[1], xi[2],
                xi[3], xi[4], xi[5],
                eul[0], eul[1], eul[2],
                xi[10], xi[11], xi[12],
                y[y_slots["alt_m"]],
                y[y_slots["rho_kg_m3"]],
                y[y_slots["T_K"]],
                ge[0], ge[1], ge[2],
            ])


def run_passive_case(case_id: str) -> dict[str, Any]:
    if case_id == "Atmos_01":
        plant = CPlant.from_build("sphere")
        r0, v0, q0, w0 = build_eci_ic(0.0, 0.0, 30000.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (-0.004178073, 0.0, 0.0))
        params: dict[str, Any] = {"CD": 0.0, "r_start": r0, "v_start": v0, "q_start": q0, "omega_start": w0}
    elif case_id == "Atmos_02":
        plant = CPlant.from_build("brick")
        r0, v0, q0, w0 = build_eci_ic(0.0, 0.0, 30000.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (9.995821927, 20.0, 30.0))
        params = {"CD": 0.0, "r_start": r0, "v_start": v0, "q_start": q0, "omega_start": w0}
    elif case_id == "Atmos_03":
        plant = CPlant.from_build("brick")
        r0, v0, q0, w0 = build_eci_ic(0.0, 0.0, 30000.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (9.995821927, 20.0, 30.0))
        params = {"CD": 0.0, "Clp": -1.0, "Cmq": -1.0, "Cnr": -1.0, "r_start": r0, "v_start": v0, "q_start": q0, "omega_start": w0}
    elif case_id == "Atmos_04":
        plant = CPlant.from_build("sphere")
        r0, v0, q0, w0 = build_eci_ic(
            0.0, 0.0, 30000.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (10.0, 20.0, 30.0),
            spherical_earth=True, rotating_earth=False,
        )
        params = {
            "CD": 0.1, "use_spherical_earth": 1.0, "earth_omega": 0.0, "gravity_j2_scale": 0.0,
            "r_start": r0, "v_start": v0, "q_start": q0, "omega_start": w0,
        }
    elif case_id == "Atmos_05":
        plant = CPlant.from_build("sphere")
        r0, v0, q0, w0 = build_eci_ic(
            0.0, 0.0, 30000.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (9.995821927, 20.0, 30.0),
            spherical_earth=True, rotating_earth=True,
        )
        params = {
            "CD": 0.1, "use_spherical_earth": 1.0, "gravity_j2_scale": 0.0,
            "r_start": r0, "v_start": v0, "q_start": q0, "omega_start": w0,
        }
    elif case_id == "Atmos_06":
        plant = CPlant.from_build("sphere")
        r0, v0, q0, w0 = build_eci_ic(0.0, 0.0, 30000.0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (-0.004178073, 0.0, 0.0))
        params = {"CD": 0.1, "r_start": r0, "v_start": v0, "q_start": q0, "omega_start": w0}
    elif case_id == "Atmos_09":
        plant = CPlant.from_build("sphere")
        r0, v0, q0, w0 = build_eci_ic(0.0, 0.0, 0.0, (0.0, 1000.0, -1000.0), (0.0, 0.0, 90.0), (0.0, 0.0, 0.0))
        params = {"CD": 0.1, "r_start": r0, "v_start": v0, "q_start": q0, "omega_start": w0}
    elif case_id in ("Atmos_07", "Atmos_08", "Atmos_10"):
        plant = CPlant.from_build("sphere")
        v_ned0 = (1000.0, 0.0, -1000.0) if case_id == "Atmos_10" else (0.0, 0.0, 0.0)
        w_ecef0 = (0.0, 0.0, 0.0) if case_id == "Atmos_10" else (-0.004178073, 0.0, 0.0)
        r0, v0, q0, w0 = build_eci_ic(0.0, 0.0, 0.0 if case_id == "Atmos_10" else 30000.0, v_ned0, (0.0, 0.0, 0.0), w_ecef0)
        params = {"CD": 0.1, "r_start": r0, "v_start": v0, "q_start": q0, "omega_start": w0}
        if case_id == "Atmos_07":
            params["wind_e0_mps"] = 20.0 * FT2M
        elif case_id == "Atmos_08":
            params["wind_e0_mps"] = -20.0 * FT2M
            params["wind_e_slope"] = 0.003
    else:
        raise ValueError(f"Unknown passive case {case_id}")

    t_end, dt_out = 30.0, 0.01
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


def run_orbital_case(spec: OrbitalCaseSpec, plant: CPlant) -> dict[str, Any]:
    veh = VEHICLES[spec.veh]
    r_orb, v_orb = spec.orb
    r0, v0, q0, w0 = build_orbital_ic(
        r_orb, v_orb, spec.att,
        rate_mode=spec.rmode,
        euler_order=spec.order,
        extra_lvlh_rate_deg_s=spec.extra,
    )
    base_params: dict[str, Any] = {
        "r_start": r0, "v_start": v0, "q_start": q0, "omega_start": w0,
        "qnorm_gain": 0.0,
        "F_ctrl_bx": 0.0, "F_ctrl_by": 0.0, "F_ctrl_bz": 0.0,
        "M_ctrl_bx": 0.0, "M_ctrl_by": 0.0, "M_ctrl_bz": 0.0,
        "grav_order": spec.grav,
        "use_third_body": spec.tb,
        "use_grav_gradient": spec.gg,
        "atmos_mode": spec.atmos,
        "f107": spec.f107,
        "f107_bar": spec.f107,
        "ap": spec.ap,
        "CD": spec.CD,
        **veh,
    }
    p_base = plant.make_params(base_params)
    t_end, dt_out = 28800.0, 60.0
    t_grid = np.round(np.arange(0.0, t_end + 0.5 * dt_out, dt_out), 6)

    t_wall0 = time.perf_counter()
    solve_s = 0.0
    x_cur = np.concatenate([r0, v0, q0, w0])
    if spec.pulse is None:
        segments = [(0.0, t_end, p_base)]
    else:
        t_on, t_off, wrench = spec.pulse
        p_on = p_base.copy()
        for k, val in wrench.items():
            p_on[plant.p_slot(k)] = val
        segments = [(0.0, t_on, p_base), (t_on, t_off, p_on), (t_off, t_end, p_base)]

    ts_out: list[np.ndarray] = []
    xs_out: list[np.ndarray] = []
    ps_out: list[np.ndarray] = []
    for t0, t1, p_seg in segments:
        ts0 = time.perf_counter()
        sol = solve_ivp(
            lambda t, x, _p=p_seg: plant.rhs(t, x, _p),
            (t0, t1),
            x_cur,
            method="DOP853",
            dense_output=True,
            rtol=1e-12,
            atol=1e-12,
        )
        solve_s += time.perf_counter() - ts0
        if not sol.success:
            raise RuntimeError(f"{spec.id} segment [{t0}, {t1}] failed: {sol.message}")
        mask = (t_grid >= t0 - 1e-9) & (t_grid < t1 - 1e-9) if t1 < t_end - 1e-9 else t_grid >= t0 - 1e-9
        if ts_out and mask.any() and t_grid[mask][0] <= ts_out[-1][-1] + 1e-9:
            mask[np.argmax(mask)] = False
        t_sel = t_grid[mask]
        if t_sel.size > 0:
            ts_out.append(t_sel)
            xs_out.append(sol.sol(t_sel).T)
            ps_out.extend([p_seg] * t_sel.size)
        x_cur = sol.y[:, -1].copy()

    t_all = np.concatenate(ts_out)
    x_all = np.vstack(xs_out)
    out_csv = RESULTS_DIR / f"{spec.id.lower()}_rumoca.csv"
    _write_orbital_csv(out_csv, t_all, x_all, ps_out, plant)
    total_s = time.perf_counter() - t_wall0
    print(
        f"[ok] {spec.id}: {t_all.size} rows, solve={solve_s*1000:.1f} ms "
        f"({t_end/solve_s:.0f}x RT), total={total_s*1000:.1f} ms -> {out_csv.relative_to(REPO_ROOT)}"
    )
    return {
        "case": spec.id,
        "csv": out_csv,
        "sim_duration_s": t_end,
        "solve_ms": solve_s * 1000.0,
        "total_ms": total_s * 1000.0,
        "solve_rtf": t_end / solve_s,
    }


def integrate_staged_rocket(
    *,
    pitch_deg: float = 55.22,
    coast_s: float = 96.79,
    t_end: float = 200.0,
    k_jet: float = 0.5,
    qnorm_gain: float = 1.0,
    use_smooth_aero: float = 0.0,
    ascent_max_step: float = 0.25,
    orbit_max_step: float = 0.25,
    stop_on_impact: bool = False,
    plant: CPlant | None = None,
) -> dict[str, Any]:
    """Integrate the 14-state two-stage rocket across staging events and optional impact detection."""
    if plant is None:
        plant = CPlant.from_build("rocket")

    r0, v0, q0, w0 = build_eci_ic(
        0.0, 0.0, 0.0,
        (0.0, 0.0, -0.32808399),
        (0.0, pitch_deg, 90.0),
        (0.0, 0.0, 0.0),
    )
    m0 = 314000.0
    p_base = plant.make_params({
        "r_start": r0, "v_start": v0, "q_start": q0, "omega_start": w0,
        "m_start": m0, "k_jet": k_jet, "qnorm_gain": qnorm_gain, "use_smooth_aero": use_smooth_aero,
    })
    cmd_slots = StagingController.cmd_slots(plant)
    ctrl = StagingController(coast_duration_s=coast_s)

    t_cur = 0.0
    x_cur = np.concatenate([r0, v0, q0, w0, [m0]])
    segments: list[tuple[FlightPhase, float, float, Any, np.ndarray]] = []
    burnout_state: np.ndarray | None = None
    impacted = False
    t_impact: float | None = None
    solve_s = 0.0

    while t_cur < t_end - 1e-13:
        phase_now = ctrl.phase
        p_phase = ctrl.apply_to_params(p_base, cmd_slots, ctrl.command(t_cur, x_cur))

        events: list[Any] = []
        if phase_now != FlightPhase.ORBIT:
            def stage_ev(t: float, x: np.ndarray, _c: StagingController = ctrl) -> float:
                return _c.event_fn(t, x, m_idx=13)

            stage_ev.terminal = True  # type: ignore[attr-defined]
            stage_ev.direction = -1.0  # type: ignore[attr-defined]
            events.append(stage_ev)
            max_step = ascent_max_step
        else:
            if stop_on_impact:
                def impact_ev(t: float, x: np.ndarray) -> float:
                    return float(math.sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]) - RE_WGS84)

                impact_ev.terminal = True  # type: ignore[attr-defined]
                impact_ev.direction = -1.0  # type: ignore[attr-defined]
                events.append(impact_ev)
            max_step = orbit_max_step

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
            raise RuntimeError(f"Staged rocket phase {phase_now} failed: {sol.message}")

        t_hit = float(sol.t[-1])
        segments.append((phase_now, t_cur, t_hit, sol, p_phase))
        x_hit = sol.y[:, -1].copy()

        if phase_now != FlightPhase.ORBIT and sol.t_events and len(sol.t_events[0]) > 0:
            t_cur = float(sol.t_events[0][0])
            x_cur = ctrl.transition(t_cur, x_hit, m_idx=13)
            if ctrl.phase == FlightPhase.ORBIT:
                burnout_state = x_cur.copy()
        elif phase_now == FlightPhase.ORBIT and stop_on_impact and sol.t_events and len(sol.t_events[0]) > 0:
            impacted = True
            t_impact = float(sol.t_events[0][0])
            break
        else:
            t_cur = t_hit
            x_cur = x_hit

    return {
        "plant": plant,
        "ctrl": ctrl,
        "segments": segments,
        "burnout_state": burnout_state,
        "impacted": impacted,
        "t_impact": t_impact,
        "solve_s": solve_s,
    }


def run_case17(k_jet: float = 0.5, out_name: str = "case17_rumoca.csv", dt_out: float = 0.01) -> dict[str, Any]:
    t_end = 200.0
    t_grid = np.round(np.arange(0.0, t_end + 0.5 * dt_out, dt_out), 6)

    t_wall0 = time.perf_counter()
    sim = integrate_staged_rocket(
        pitch_deg=55.22,
        coast_s=96.79,
        t_end=t_end,
        k_jet=k_jet,
        qnorm_gain=1.0,
        ascent_max_step=0.25,
        orbit_max_step=0.25,
        stop_on_impact=False,
    )
    plant: CPlant = sim["plant"]
    ctrl: StagingController = sim["ctrl"]
    solve_s: float = sim["solve_s"]

    ts_out: list[np.ndarray] = []
    xs_out: list[np.ndarray] = []
    ps_out: list[np.ndarray] = []
    for _phase, t0, t1, sol, p_phase in sim["segments"]:
        mask = (t_grid >= t0 - 1e-12) & (t_grid < t1 - 1e-12) if t1 < t_end - 1e-12 else t_grid >= t0 - 1e-12
        if ts_out and mask.any() and t_grid[mask][0] <= ts_out[-1][-1] + 1e-12:
            mask[np.argmax(mask)] = False
        t_sel = t_grid[mask]
        if t_sel.size > 0:
            ts_out.append(t_sel)
            xs_out.append(sol.sol(t_sel).T)
            ps_out.extend([p_phase] * t_sel.size)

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


def _timing_entry(res: dict[str, Any]) -> dict[str, float]:
    return {
        "sim_duration_s": res["sim_duration_s"],
        "solve_ms": res["solve_ms"],
        "total_ms": res["total_ms"],
        "solve_rtf": res["solve_rtf"],
    }


def main() -> None:
    timings: dict[str, Any] = {}
    for cid in PASSIVE_CASE_IDS:
        res = run_passive_case(cid)
        timings[cid] = _timing_entry(res)
    c17 = run_case17(k_jet=0.5, out_name="case17_rumoca.csv")
    timings["Atmos_17"] = {
        **_timing_entry(c17),
        "events": {
            "t_bo1": c17["t_bo1"],
            "t_stage": c17["t_stage"],
            "t_bo2": c17["t_bo2"],
        },
    }
    orb_plant = CPlant.from_build("orbital")
    for spec in ORBITAL_CASES:
        ores = run_orbital_case(spec, orb_plant)
        timings[ores["case"]] = _timing_entry(ores)
    timings_path = RESULTS_DIR / "sim_timings.json"
    timings_path.parent.mkdir(parents=True, exist_ok=True)
    timings_path.write_text(json.dumps(timings, indent=2) + "\n")


if __name__ == "__main__":
    main()
