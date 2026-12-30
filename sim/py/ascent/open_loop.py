"""Open-loop two-stage rocket ascent-to-orbit continuation and CSV export."""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from controller.staging import FlightPhase, StagingController
from sim.py.ic_builder import J2_WGS84, MU_WGS84, RE_WGS84
from sim.py.plant_wrapper import CPlant
from sim.py.run_nesc import integrate_staged_rocket


def orbital_elements_j2(r: np.ndarray, v: np.ndarray) -> dict[str, float]:
    """Compute osculating Keplerian elements and exact WGS-84 J2 specific mechanical energy."""
    r = np.asarray(r, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    rmag = float(np.linalg.norm(r))
    vmag = float(np.linalg.norm(v))
    sin_lat = float(r[2]) / rmag

    eps_2body = 0.5 * vmag * vmag - MU_WGS84 / rmag
    e_j2 = 0.5 * vmag * vmag - (MU_WGS84 / rmag) * (
        1.0 - 0.5 * J2_WGS84 * (RE_WGS84 / rmag) ** 2 * (3.0 * sin_lat * sin_lat - 1.0)
    )
    a = -MU_WGS84 / (2.0 * eps_2body) if abs(eps_2body) > 1e-12 else math.inf
    h_vec = np.cross(r, v)
    h_mag = float(np.linalg.norm(h_vec))
    e_vec = np.cross(v, h_vec) / MU_WGS84 - r / rmag
    ecc = float(np.linalg.norm(e_vec))
    rp = a * (1.0 - ecc)
    ra = a * (1.0 + ecc)
    period_s = 2.0 * math.pi * math.sqrt(a**3 / MU_WGS84) if (a > 0.0 and ecc < 1.0) else math.nan
    inc_deg = math.degrees(math.acos(np.clip(h_vec[2] / max(h_mag, 1e-12), -1.0, 1.0)))
    fpa_deg = math.degrees(math.asin(np.clip(float(np.dot(r, v)) / max(rmag * vmag, 1e-12), -1.0, 1.0)))

    return {
        "r_mag_km": rmag / 1e3,
        "alt_km": (rmag - RE_WGS84) / 1e3,
        "v_mag_mps": vmag,
        "eps_2body_j_kg": eps_2body,
        "E_j2_j_kg": e_j2,
        "a_km": a / 1e3,
        "ecc": ecc,
        "h_mag_m2_s": h_mag,
        "hp_km": (rp - RE_WGS84) / 1e3,
        "ha_km": (ra - RE_WGS84) / 1e3,
        "period_s": period_s,
        "inc_deg": inc_deg,
        "fpa_deg": fpa_deg,
    }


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
    t_wall0 = time.perf_counter()
    sim = integrate_staged_rocket(
        pitch_deg=pitch_deg,
        coast_s=coast_s,
        t_end=t_end,
        k_jet=0.5,
        qnorm_gain=qnorm_gain,
        ascent_max_step=0.25,
        orbit_max_step=np.inf,
        stop_on_impact=stop_on_impact,
        plant=plant,
    )
    ctrl: StagingController = sim["ctrl"]
    burnout_state: np.ndarray | None = sim["burnout_state"]
    solve_s: float = sim["solve_s"]

    ts_parts: list[np.ndarray] = []
    xs_parts: list[np.ndarray] = []
    phase_parts: list[np.ndarray] = []
    for phase_now, t0, t1, sol, _p_phase in sim["segments"]:
        dt_step = dt_orbit if phase_now == FlightPhase.ORBIT else dt_ascent
        n_pts = max(2, math.ceil((t1 - t0) / dt_step) + 1)
        t_sel = np.linspace(t0, t1, n_pts)
        if ts_parts and t_sel[0] <= ts_parts[-1][-1] + 1e-12:
            t_sel = t_sel[1:]
        if t_sel.size > 0:
            ts_parts.append(t_sel)
            xs_parts.append(sol.sol(t_sel).T)
            phase_parts.append(np.full(t_sel.size, phase_now.value, dtype=np.int32))

    total_s = time.perf_counter() - t_wall0
    t_all = np.concatenate(ts_parts)
    x_all = np.vstack(xs_parts)
    phases_all = np.concatenate(phase_parts)

    r_all = x_all[:, 0:3]
    v_all = x_all[:, 3:6]
    q_all = x_all[:, 6:10]
    rmag_all = np.linalg.norm(r_all, axis=1)
    vmag_all = np.linalg.norm(v_all, axis=1)
    alt_km_all = (rmag_all - RE_WGS84) / 1e3
    fpa_deg_all = np.degrees(
        np.arcsin(np.clip(np.sum(r_all * v_all, axis=1) / np.maximum(rmag_all * vmag_all, 1e-12), -1.0, 1.0))
    )

    sin_lat_all = r_all[:, 2] / rmag_all
    e_j2_all = 0.5 * vmag_all**2 - (MU_WGS84 / rmag_all) * (
        1.0 - 0.5 * J2_WGS84 * (RE_WGS84 / rmag_all) ** 2 * (3.0 * sin_lat_all**2 - 1.0)
    )
    h_mag_all = np.linalg.norm(np.cross(r_all, v_all), axis=1)
    q_err_all = np.abs(np.linalg.norm(q_all, axis=1) - 1.0)

    orb_mask = phases_all == FlightPhase.ORBIT.value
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
        "impacted": sim["impacted"],
        "t_impact": sim["t_impact"],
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
