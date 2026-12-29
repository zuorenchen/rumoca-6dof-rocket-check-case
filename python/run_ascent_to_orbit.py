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
from c_plant_wrapper import CPlant
from gnc_controller import (
    DEFAULT_GPS_POS_VRS_M,
    DEFAULT_IMU_POS_VRS_M,
    AscentGNCController,
    GNCPhase,
    GuidanceConfig,
    NavFilterKind,
    RumocaINSBackend,
    TVCControlGains,
    boxminus,
    initial_imu_state_from_cm,
)
from gnc_hardware import (
    DELTA_XCG_STAGE_M,
    LN200S_SPEC,
    S1_M_EMPTY,
    S1_M_FULL,
    S1_THRUST_N,
    S2_M_EMPTY,
    S2_M_FULL,
    S2_THRUST_N,
    TR2S_LEO_LV_SPEC,
    GPSModel,
    GPSSpec,
    IMUModel,
    IMUSpec,
    TVCActuator,
    TVCActuatorSpec,
    quat_to_dcm,
    sensor_lever_arm_b,
)
from ic_builder import J2_WGS84, MU_WGS84, RE_WGS84, build_eci_ic
from run_sim import integrate_staged_rocket
from scipy.integrate import solve_ivp

from controller import FlightPhase, StagingController

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"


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


def _cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array(
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ],
        dtype=np.float64,
    )


def _quat_norm_pos(q: np.ndarray) -> np.ndarray:
    n = float(math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]))
    if n < 1e-15:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    inv = -1.0 / n if q[0] < 0.0 else 1.0 / n
    return q * inv


def run_closed_loop_ascent_to_orbit(
    *,
    nav_filter: NavFilterKind = "mekf",
    target_alt_km: float = 370.0,
    t_end: float = 28800.0,
    dt_s: float = 0.005,
    wind_e0_mps: float = 0.0,
    wind_n0_mps: float = 0.0,
    pad_tilt_deg: float = 0.0,
    seed: int = 42,
    enable_noise: bool = True,
    imu_pos_vrs_m: tuple[float, float, float] = DEFAULT_IMU_POS_VRS_M,
    gps_pos_vrs_m: tuple[float, float, float] = DEFAULT_GPS_POS_VRS_M,
    tvc_cutoff_hz: float = 5.0,
    tvc_max_gimbal_deg: float = 15.0,
    gps_latency_s: float = 0.0,
    gps_blackout_windows: tuple[tuple[float, float], ...] = (),
    guidance_cfg: GuidanceConfig | None = None,
    control_gains: TVCControlGains | None = None,
    plant: CPlant | None = None,
    ins_backend: RumocaINSBackend | None = None,
    log_decim: int = 20,
    dt_orbit: float = 10.0,
    stop_on_impact: bool = True,
) -> dict[str, Any]:
    """Run closed-loop GNC ascent (200 Hz coupled RK4 + TVC + IMU/GPS) and 8 h orbit."""
    if plant is None:
        plant = CPlant.from_build("rocket")
    if ins_backend is None:
        ins_backend = RumocaINSBackend()

    imu_spec = IMUSpec(
        name=LN200S_SPEC.name,
        pos_vrs_m=imu_pos_vrs_m,
        rate_hz=1.0 / dt_s,
    )
    gps_spec = GPSSpec(
        name=TR2S_LEO_LV_SPEC.name,
        pos_vrs_m=gps_pos_vrs_m,
        rate_hz=TR2S_LEO_LV_SPEC.rate_hz,
        latency_s=gps_latency_s,
        blackout_windows=gps_blackout_windows,
    )
    tvc_spec = TVCActuatorSpec(cutoff_hz=tvc_cutoff_hz, max_gimbal_deg=tvc_max_gimbal_deg)

    imu = IMUModel(imu_spec, seed=seed, enable_noise=enable_noise)
    gps = GPSModel(gps_spec, seed=seed + 95, enable_noise=enable_noise)
    actuator = TVCActuator(tvc_spec)

    if guidance_cfg is None:
        guidance_cfg = GuidanceConfig(target_alt_m=target_alt_km * 1e3)
    if control_gains is None:
        control_gains = TVCControlGains(max_gimbal_deg=tvc_max_gimbal_deg)

    # Vertical pad launch (optionally perturbed by pad tilt)
    r0, v0, q0, w0 = build_eci_ic(
        0.0,
        0.0,
        0.0,
        (0.0, 0.0, -0.32808399),
        (0.0, 90.0 + pad_tilt_deg, 90.0),
        (0.0, 0.0, 0.0),
    )
    m0 = S1_M_FULL
    p_base = plant.make_params(
        {
            "r_start": r0,
            "v_start": v0,
            "q_start": q0,
            "omega_start": w0,
            "m_start": m0,
            "k_jet": 0.5,
            "qnorm_gain": 0.0,
            "use_smooth_aero": 0.0,
            "wind_e0_mps": wind_e0_mps,
            "wind_n0_mps": wind_n0_mps,
            "stage1_cmd": 1.0,
            "stage2_cmd": 0.0,
            "staged_cmd": 0.0,
            "F_ctrl_bx": 0.0,
            "F_ctrl_by": 0.0,
            "F_ctrl_bz": 0.0,
            "M_ctrl_bx": 0.0,
            "M_ctrl_by": 0.0,
            "M_ctrl_bz": 0.0,
        }
    )
    p_work = p_base.copy()
    p_ptr = plant.dptr(p_work)
    s_s1 = plant.p_slot("stage1_cmd")
    s_s2 = plant.p_slot("stage2_cmd")
    s_st = plant.p_slot("staged_cmd")
    s_fx = plant.p_slot("F_ctrl_bx")
    s_fy = plant.p_slot("F_ctrl_by")
    s_fz = plant.p_slot("F_ctrl_bz")
    s_mx = plant.p_slot("M_ctrl_bx")
    s_my = plant.p_slot("M_ctrl_by")
    s_mz = plant.p_slot("M_ctrl_bz")

    y_ftot = plant.y_slot("F_tot_b")
    y_qbar = plant.y_slot("qbar_Pa")
    y_alpha = plant.y_slot("alpha_deg")

    x0_imu = initial_imu_state_from_cm(r0, v0, q0, w0, mass_kg=m0, imu_pos_vrs_m=imu_pos_vrs_m)
    gnc = AscentGNCController(
        x0_imu,
        nav_filter=nav_filter,
        imu_spec=imu_spec,
        gps_spec=gps_spec,
        guidance_cfg=guidance_cfg,
        control_gains=control_gains,
        backend=ins_backend,
        dt_imu_s=dt_s,
    )

    x = np.concatenate([r0, v0, q0, w0, [m0]])
    truth_phase = GNCPhase.S1_BURN
    truth_s1, truth_s2, truth_staged = 1.0, 0.0, 0.0
    truth_t_bo1: float | None = None
    truth_t_stage: float | None = None
    truth_t_bo2: float | None = None
    burnout_state: np.ndarray | None = None

    gps_div = max(1, round(imu_spec.rate_hz / gps_spec.rate_hz))
    alpha_half = math.exp(-tvc_spec.omega_rad_s * (0.5 * dt_s))
    alpha_full = alpha_half * alpha_half
    max_ascent_steps = math.ceil(600.0 / dt_s)

    log_t: list[float] = []
    log_x: list[np.ndarray] = []
    log_phase: list[int] = []
    log_delta_cmd: list[np.ndarray] = []
    log_delta_act: list[np.ndarray] = []
    log_qbar: list[float] = []
    log_aoa: list[float] = []
    log_gems: list[float] = []
    log_nav_err: list[np.ndarray] = []
    log_nav_sig: list[np.ndarray] = []

    sat_accel_count = 0
    sat_gyro_count = 0
    max_tvc_deg = 0.0
    max_qbar_kpa = 0.0
    max_aoa_deg = 0.0
    gems_peak_deg = 0.0

    def _apply_truth_inputs(delta_rad: np.ndarray, mass_kg: float) -> tuple[np.ndarray, np.ndarray]:
        thrust_n = S1_THRUST_N if truth_s1 > 0.5 else (S2_THRUST_N if truth_s2 > 0.5 else 0.0)
        f_ctrl, m_ctrl = actuator.wrench(delta_rad, thrust_n, mass_kg, truth_staged > 0.5)
        p_work[s_s1] = truth_s1
        p_work[s_s2] = truth_s2
        p_work[s_st] = truth_staged
        p_work[s_fx], p_work[s_fy], p_work[s_fz] = f_ctrl[0], f_ctrl[1], f_ctrl[2]
        p_work[s_mx], p_work[s_my], p_work[s_mz] = m_ctrl[0], m_ctrl[1], m_ctrl[2]
        return f_ctrl, m_ctrl

    t_wall0 = time.perf_counter()
    t_ascent0 = t_wall0
    impacted_ascent = False
    t_impact: float | None = None

    def _log_snapshot(
        t_snap: float,
        x_snap: np.ndarray,
        phase_snap: GNCPhase,
        staged_snap: bool,
        cmd_snap: Any,
        delta_snap: np.ndarray,
        qbar_snap: float,
        aoa_snap: float,
    ) -> None:
        c_ib = quat_to_dcm(x_snap[6:10])
        r_imu_b = sensor_lever_arm_b(imu_pos_vrs_m, float(x_snap[13]), staged_snap)
        x_true_imu = np.concatenate(
            [
                x_snap[0:3] + c_ib @ r_imu_b,
                x_snap[3:6] + c_ib @ _cross3(x_snap[10:13], r_imu_b),
                _quat_norm_pos(x_snap[6:10]),
                imu.gyro_bias_total,
                imu.accel_bias_total,
            ]
        )
        log_t.append(t_snap)
        log_x.append(x_snap.copy())
        log_phase.append(int(phase_snap))
        log_delta_cmd.append(cmd_snap.delta_cmd_rad.copy())
        log_delta_act.append(delta_snap.copy())
        log_qbar.append(qbar_snap)
        log_aoa.append(aoa_snap)
        log_gems.append(math.degrees(cmd_snap.psi_gems_rad))
        log_nav_err.append(boxminus(gnc.nav.x, x_true_imu))
        log_nav_sig.append(np.sqrt(np.maximum(np.diag(gnc.nav.P), 0.0)))

    # Initial t = 0 sensor sample & command (zero-dt initialization)
    _apply_truth_inputs(actuator.delta, float(x[13]))
    dx0 = plant.rhs_ptr(0.0, x, p_ptr)
    y0 = plant.refresh_ptr(0.0, x, p_ptr)
    imu_r0 = imu.sample(0.0, y0[y_ftot : y_ftot + 3].copy(), float(x[13]), x[10:13], dx0[10:13], False, dt_s=0.0)
    gps_r0 = gps.sample(0.0, x[0:3], x[3:6], x[6:10], x[10:13], float(x[13]), False)
    cmd = gnc.step(0.0, imu_r0, gps_r0)
    _log_snapshot(0.0, x, truth_phase, False, cmd, actuator.delta, float(y0[y_qbar]) * 1e-3, float(y0[y_alpha]))

    for k in range(max_ascent_steps):
        t = k * dt_s
        t_mid = t + 0.5 * dt_s
        t_next = t + dt_s

        # Truth-side physical staging command execution (GNC controls ignition time)
        if truth_phase == GNCPhase.COAST and cmd.staged_cmd > 0.5:
            truth_t_stage = t
            dx_fwd = np.array([DELTA_XCG_STAGE_M, 0.0, 0.0], dtype=np.float64)
            c_ib = quat_to_dcm(x[6:10])
            x[0:3] += c_ib @ dx_fwd
            x[3:6] += c_ib @ _cross3(x[10:13], dx_fwd)
            x[13] = S2_M_FULL
            truth_s1, truth_s2, truth_staged = 0.0, 1.0, 1.0
            truth_phase = GNCPhase.S2_BURN
            actuator.reset()

        staged_interval = truth_staged > 0.5

        # Coupled 4th-order RK4 step for RocketPlant6DOF + exact ZOH 5 Hz LPF TVC actuator
        cmd_sat = actuator.clamp_angles(cmd.delta_cmd_rad)
        d0 = actuator.delta
        dm = actuator.clamp_angles(cmd_sat + (d0 - cmd_sat) * alpha_half)
        d1 = actuator.clamp_angles(cmd_sat + (d0 - cmd_sat) * alpha_full)

        _apply_truth_inputs(d0, float(x[13]))
        k1 = plant.rhs_ptr(t, x, p_ptr)
        x2 = x + 0.5 * dt_s * k1
        _apply_truth_inputs(dm, float(x2[13]))
        k2 = plant.rhs_ptr(t_mid, x2, p_ptr)
        x3 = x + 0.5 * dt_s * k2
        _apply_truth_inputs(dm, float(x3[13]))
        k3 = plant.rhs_ptr(t_mid, x3, p_ptr)
        # Midpoint non-gravitational force & aero telemetry match LN-200S Δv/Δθ over [t, t_next]
        y_mid = plant.refresh_ptr(t_mid, x3, p_ptr)
        f_mid_b = y_mid[y_ftot : y_ftot + 3].copy()
        qbar_kpa = float(y_mid[y_qbar]) * 1e-3
        aoa_deg = float(y_mid[y_alpha])
        x4 = x + dt_s * k3
        _apply_truth_inputs(d1, float(x4[13]))
        k4 = plant.rhs_ptr(t_next, x4, p_ptr)

        x = x + (dt_s / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        x[6:10] = _quat_norm_pos(x[6:10])
        actuator.delta = d1

        # Sample IMU (200 Hz, interval-averaged over [t, t_next]) & GPS (5 Hz at t_next)
        imu_r = imu.sample(t_next, f_mid_b, float(x3[13]), x3[10:13], k3[10:13], staged_interval, dt_s=dt_s)
        if imu_r.saturated_accel:
            sat_accel_count += 1
        if imu_r.saturated_gyro:
            sat_gyro_count += 1

        # Truth-side solid grain depletion burnout at t_next
        burnout_s2_now = False
        if truth_phase == GNCPhase.S1_BURN and x[13] <= S1_M_EMPTY:
            x[13] = S1_M_EMPTY
            truth_s1 = 0.0
            truth_t_bo1 = t_next
            truth_phase = GNCPhase.COAST
            actuator.reset()
        elif truth_phase == GNCPhase.S2_BURN and x[13] <= S2_M_EMPTY:
            x[13] = S2_M_EMPTY
            truth_s2 = 0.0
            truth_t_bo2 = t_next
            truth_phase = GNCPhase.ORBIT
            burnout_state = x.copy()
            actuator.reset()
            burnout_s2_now = True

        staged_end = truth_staged > 0.5
        gps_r = (
            gps.sample(t_next, x[0:3], x[3:6], x[6:10], x[10:13], float(x[13]), staged_end)
            if ((k + 1) % gps_div == 0)
            else None
        )

        # Flight software step at t_next (consumes ONLY sensor readings)
        cmd = gnc.step(t_next, imu_r, gps_r)

        # Track peak diagnostics
        tvc_mag_deg = math.degrees(math.hypot(float(actuator.delta[0]), float(actuator.delta[1])))
        max_tvc_deg = max(max_tvc_deg, tvc_mag_deg)
        max_qbar_kpa = max(max_qbar_kpa, qbar_kpa)
        if truth_phase == GNCPhase.S1_BURN and t_next > 10.0 and abs(aoa_deg) > max_aoa_deg:
            max_aoa_deg = abs(aoa_deg)
        gems_peak_deg = max(gems_peak_deg, abs(math.degrees(cmd.psi_gems_rad)))

        if ((k + 1) % log_decim == 0) or burnout_s2_now:
            _log_snapshot(t_next, x, truth_phase, staged_end, cmd, actuator.delta, qbar_kpa, aoa_deg)

        if burnout_s2_now:
            break

        if stop_on_impact and t_next > 10.0 and float(np.linalg.norm(x[0:3])) < RE_WGS84:
            impacted_ascent = True
            t_impact = t_next
            break

    ascent_wall_s = time.perf_counter() - t_ascent0

    t_asc = np.asarray(log_t, dtype=np.float64)
    x_asc = np.vstack(log_x)
    ph_asc = np.asarray(log_phase, dtype=np.int32)
    nav_err = np.vstack(log_nav_err)
    nav_sig = np.vstack(log_nav_sig)

    # Long-horizon 8 h orbital continuation via DOP853 on unmodified RocketPlant6DOF
    impacted = impacted_ascent
    t_orb_arr = np.empty(0, dtype=np.float64)
    x_orb_arr = np.empty((0, 14), dtype=np.float64)
    orbit_solve_s = 0.0
    if burnout_state is not None and not impacted_ascent and t_asc[-1] < t_end:
        p_orb = p_base.copy()
        p_orb[s_s1], p_orb[s_s2], p_orb[s_st] = 0.0, 0.0, 1.0
        p_orb[s_fx] = p_orb[s_fy] = p_orb[s_fz] = 0.0
        p_orb[s_mx] = p_orb[s_my] = p_orb[s_mz] = 0.0
        events: list[Any] = []
        if stop_on_impact:
            def impact_ev(t_ev: float, x_ev: np.ndarray) -> float:
                return float(math.sqrt(x_ev[0] ** 2 + x_ev[1] ** 2 + x_ev[2] ** 2) - RE_WGS84)

            impact_ev.terminal = True  # type: ignore[attr-defined]
            impact_ev.direction = -1.0  # type: ignore[attr-defined]
            events.append(impact_ev)

        t_o0 = time.perf_counter()
        sol = solve_ivp(
            lambda t_ev, x_ev: plant.rhs(t_ev, x_ev, p_orb),
            (float(t_asc[-1]), t_end),
            burnout_state,
            method="DOP853",
            events=events if events else None,
            dense_output=True,
            rtol=1e-12,
            atol=1e-12,
        )
        orbit_solve_s = time.perf_counter() - t_o0
        if not sol.success:
            raise RuntimeError(f"Closed-loop orbit continuation failed: {sol.message}")
        t_hit = float(sol.t[-1])
        n_pts = max(2, math.ceil((t_hit - float(t_asc[-1])) / dt_orbit) + 1)
        t_sel = np.linspace(float(t_asc[-1]), t_hit, n_pts)[1:]
        if t_sel.size > 0:
            t_orb_arr = t_sel
            x_orb_arr = sol.sol(t_sel).T
        if stop_on_impact and sol.t_events and len(sol.t_events[0]) > 0:
            impacted = True
            t_impact = float(sol.t_events[0][0])

    total_s = time.perf_counter() - t_wall0
    t_all = np.concatenate([t_asc, t_orb_arr]) if t_orb_arr.size > 0 else t_asc
    x_all = np.vstack([x_asc, x_orb_arr]) if t_orb_arr.size > 0 else x_asc
    phases_all = np.concatenate([ph_asc, np.full(t_orb_arr.size, int(GNCPhase.ORBIT), dtype=np.int32)])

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

    orb_mask = phases_all == int(GNCPhase.ORBIT)
    if np.sum(orb_mask) > 1:
        r_orb = r_all[orb_mask]
        ang = np.unwrap(np.arctan2(r_orb[:, 1], r_orb[:, 0]))
        n_orbits = float((ang[-1] - ang[0]) / (2.0 * math.pi))
        min_orb_alt_km = float(np.min(alt_km_all[orb_mask]))
        max_orb_alt_km = float(np.max(alt_km_all[orb_mask]))
        e_j2_orb = e_j2_all[orb_mask]
        h_orb = h_mag_all[orb_mask]
        rel_e_j2_drift = float(np.max(np.abs(e_j2_orb - e_j2_orb[0]))) / max(abs(float(e_j2_orb[0])), 1e-12)
        rel_h_drift = float(np.max(np.abs(h_orb - h_orb[0]))) / max(float(h_orb[0]), 1e-12)
        max_q_err_orb = float(np.max(q_err_all[orb_mask]))
    else:
        n_orbits = 0.0
        min_orb_alt_km = max_orb_alt_km = rel_e_j2_drift = rel_h_drift = max_q_err_orb = math.nan

    bo_elems = orbital_elements_j2(burnout_state[0:3], burnout_state[3:6]) if burnout_state is not None else {}

    # Navigation accuracy & 3-sigma consistency metrics
    pos_err_norm = np.linalg.norm(nav_err[:, 0:3], axis=1)
    vel_err_norm = np.linalg.norm(nav_err[:, 3:6], axis=1)
    att_err_deg = np.degrees(np.linalg.norm(nav_err[:, 6:9], axis=1))
    pos_in_3sig = np.all(np.abs(nav_err[:, 0:3]) <= 3.0 * nav_sig[:, 0:3], axis=1)
    vel_in_3sig = np.all(np.abs(nav_err[:, 3:6]) <= 3.0 * nav_sig[:, 3:6], axis=1)
    att_in_3sig = np.all(np.abs(nav_err[:, 6:9]) <= 3.0 * nav_sig[:, 6:9], axis=1)

    return {
        "nav_filter": nav_filter,
        "imu_name": imu_spec.name,
        "gps_name": gps_spec.name,
        "target_alt_km": target_alt_km,
        "wind_e0_mps": wind_e0_mps,
        "wind_n0_mps": wind_n0_mps,
        "pad_tilt_deg": pad_tilt_deg,
        "t_end_requested_s": t_end,
        "t_end_actual_s": float(t_all[-1]),
        "t_bo1": truth_t_bo1,
        "t_stage": truth_t_stage,
        "t_bo2": truth_t_bo2,
        "coast_s": (truth_t_stage - truth_t_bo1) if (truth_t_stage is not None and truth_t_bo1 is not None) else math.nan,
        "impacted": impacted,
        "t_impact": t_impact,
        "n_orbits": n_orbits,
        "min_orb_alt_km": min_orb_alt_km,
        "max_orb_alt_km": max_orb_alt_km,
        "rel_e_j2_drift": rel_e_j2_drift,
        "rel_h_drift": rel_h_drift,
        "max_q_err_orb": max_q_err_orb,
        "burnout_elements": bo_elems,
        "ascent_wall_s": ascent_wall_s,
        "ascent_rtf": float(t_asc[-1]) / max(ascent_wall_s, 1e-12),
        "orbit_solve_ms": orbit_solve_s * 1000.0,
        "total_s": total_s,
        "solve_rtf": float(t_all[-1]) / max(total_s, 1e-12),
        "max_tvc_deg": max_tvc_deg,
        "max_qbar_kpa": max_qbar_kpa,
        "max_aoa_deg": max_aoa_deg,
        "gems_peak_deg": gems_peak_deg,
        "sat_accel_count": sat_accel_count,
        "sat_gyro_count": sat_gyro_count,
        "nav_pos_rmse_m": float(np.sqrt(np.mean(pos_err_norm**2))),
        "nav_vel_rmse_mps": float(np.sqrt(np.mean(vel_err_norm**2))),
        "nav_att_rmse_deg": float(np.sqrt(np.mean(att_err_deg**2))),
        "nav_bo_pos_err_m": float(pos_err_norm[-1]),
        "nav_bo_vel_err_mps": float(vel_err_norm[-1]),
        "nav_bo_att_err_deg": float(att_err_deg[-1]),
        "nav_pos_3sig_pct": float(100.0 * np.mean(pos_in_3sig)),
        "nav_vel_3sig_pct": float(100.0 * np.mean(vel_in_3sig)),
        "nav_att_3sig_pct": float(100.0 * np.mean(att_in_3sig)),
        "t": t_all,
        "x": x_all,
        "phases": phases_all,
        "alt_km": alt_km_all,
        "v_mps": vmag_all,
        "fpa_deg": fpa_deg_all,
        "E_j2": e_j2_all,
        "h_mag": h_mag_all,
        "q_err": q_err_all,
        # Ascent diagnostics arrays
        "t_asc": t_asc,
        "ph_asc": ph_asc,
        "delta_cmd_deg": np.degrees(np.vstack(log_delta_cmd)),
        "delta_act_deg": np.degrees(np.vstack(log_delta_act)),
        "qbar_kpa": np.asarray(log_qbar, dtype=np.float64),
        "aoa_deg": np.asarray(log_aoa, dtype=np.float64),
        "gems_deg": np.asarray(log_gems, dtype=np.float64),
        "nav_err": nav_err,
        "nav_sig": nav_sig,
    }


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


def _clean_num(val: float | None) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _summarize_run(res: dict[str, Any]) -> dict[str, Any]:
    bo = {k: _clean_num(v) for k, v in res["burnout_elements"].items()}
    return {
        "pitch_deg": _clean_num(res["pitch_deg"]),
        "coast_s": _clean_num(res["coast_s"]),
        "t_bo1": _clean_num(res["t_bo1"]),
        "t_stage": _clean_num(res["t_stage"]),
        "t_bo2": _clean_num(res["t_bo2"]),
        "burnout_elements": bo,
        "impacted": bool(res["impacted"]),
        "t_impact": _clean_num(res["t_impact"]),
        "n_orbits": _clean_num(res["n_orbits"]),
        "min_orb_alt_km": _clean_num(res["min_orb_alt_km"]),
        "max_orb_alt_km": _clean_num(res["max_orb_alt_km"]),
        "rel_e_j2_drift": _clean_num(res["rel_e_j2_drift"]),
        "rel_h_drift": _clean_num(res["rel_h_drift"]),
        "max_q_err_orb": _clean_num(res["max_q_err_orb"]),
        "solve_ms": _clean_num(res["solve_ms"]),
        "solve_rtf": _clean_num(res["solve_rtf"]),
    }


def _summarize_gnc_run(res: dict[str, Any]) -> dict[str, Any]:
    bo = {k: _clean_num(v) for k, v in res["burnout_elements"].items()}
    return {
        "nav_filter": res["nav_filter"],
        "imu_name": res["imu_name"],
        "gps_name": res["gps_name"],
        "target_alt_km": _clean_num(res["target_alt_km"]),
        "t_bo1": _clean_num(res["t_bo1"]),
        "coast_s": _clean_num(res["coast_s"]),
        "t_stage": _clean_num(res["t_stage"]),
        "t_bo2": _clean_num(res["t_bo2"]),
        "burnout_elements": bo,
        "impacted": bool(res["impacted"]),
        "t_impact": _clean_num(res["t_impact"]),
        "n_orbits": _clean_num(res["n_orbits"]),
        "min_orb_alt_km": _clean_num(res["min_orb_alt_km"]),
        "max_orb_alt_km": _clean_num(res["max_orb_alt_km"]),
        "rel_e_j2_drift": _clean_num(res["rel_e_j2_drift"]),
        "rel_h_drift": _clean_num(res["rel_h_drift"]),
        "max_q_err_orb": _clean_num(res["max_q_err_orb"]),
        "max_tvc_deg": _clean_num(res["max_tvc_deg"]),
        "max_qbar_kpa": _clean_num(res["max_qbar_kpa"]),
        "max_aoa_deg": _clean_num(res["max_aoa_deg"]),
        "gems_peak_deg": _clean_num(res["gems_peak_deg"]),
        "sat_accel_count": int(res["sat_accel_count"]),
        "sat_gyro_count": int(res["sat_gyro_count"]),
        "nav_pos_rmse_m": _clean_num(res["nav_pos_rmse_m"]),
        "nav_vel_rmse_mps": _clean_num(res["nav_vel_rmse_mps"]),
        "nav_att_rmse_deg": _clean_num(res["nav_att_rmse_deg"]),
        "nav_bo_pos_err_m": _clean_num(res["nav_bo_pos_err_m"]),
        "nav_bo_vel_err_mps": _clean_num(res["nav_bo_vel_err_mps"]),
        "nav_bo_att_err_deg": _clean_num(res["nav_bo_att_err_deg"]),
        "nav_pos_3sig_pct": _clean_num(res["nav_pos_3sig_pct"]),
        "nav_vel_3sig_pct": _clean_num(res["nav_vel_3sig_pct"]),
        "nav_att_3sig_pct": _clean_num(res["nav_att_3sig_pct"]),
        "ascent_wall_s": _clean_num(res["ascent_wall_s"]),
        "ascent_rtf": _clean_num(res["ascent_rtf"]),
        "orbit_solve_ms": _clean_num(res["orbit_solve_ms"]),
        "total_s": _clean_num(res["total_s"]),
        "solve_rtf": _clean_num(res["solve_rtf"]),
    }


def main() -> None:
    import json

    parser = argparse.ArgumentParser(description="Run two-stage rocket ascent-to-orbit continuation simulation.")
    parser.add_argument("--pitch-deg", type=float, default=54.0, help="Open-loop orbital launch initial pitch [deg].")
    parser.add_argument("--coast-s", type=float, default=160.0, help="Open-loop S1-to-S2 coast duration [s].")
    parser.add_argument("--t-end", type=float, default=28800.0, help="Total simulation horizon [s] (default 8 h).")
    parser.add_argument(
        "--nav-filter",
        choices=("mekf", "ukf", "both", "none"),
        default="both",
        help="Closed-loop GNC navigation filter(s) to execute.",
    )
    parser.add_argument("--target-alt-km", type=float, default=370.0, help="Closed-loop circular orbit target [km].")
    parser.add_argument("--wind-e0", type=float, default=0.0, help="East crosswind perturbation [m/s].")
    parser.add_argument("--pad-tilt-deg", type=float, default=0.0, help="Launch pad tilt perturbation [deg].")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic sensor noise RNG seed.")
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
    parser.add_argument(
        "--gnc-plot",
        type=Path,
        default=PLOTS_DIR / "ascent_to_orbit_gnc.png",
        help="Output PNG path for the closed-loop GNC diagnostics figure.",
    )
    parser.add_argument(
        "--tvc-plot",
        type=Path,
        default=PLOTS_DIR / "ascent_to_orbit_tvc.png",
        help="Output PNG path for the dedicated TVC command & actuator response figure.",
    )
    parser.add_argument(
        "--json-out",
        default=str(RESULTS_DIR / "ascent_to_orbit_metrics.json"),
        help="Output JSON metrics path (empty string disables).",
    )
    args = parser.parse_args()

    plant = CPlant.from_build("rocket")
    nom = run_launch_continuation(pitch_deg=55.22, coast_s=96.79, t_end=args.t_end, stop_on_impact=True, plant=plant)
    orb = run_launch_continuation(
        pitch_deg=args.pitch_deg, coast_s=args.coast_s, t_end=args.t_end, stop_on_impact=True, plant=plant
    )

    gnc_runs: list[dict[str, Any]] = []
    if args.nav_filter != "none":
        ins_backend = RumocaINSBackend()
        filters: list[NavFilterKind] = ["mekf", "ukf"] if args.nav_filter == "both" else [args.nav_filter]
        for nf in filters:
            res = run_closed_loop_ascent_to_orbit(
                nav_filter=nf,
                target_alt_km=args.target_alt_km,
                t_end=args.t_end,
                wind_e0_mps=args.wind_e0,
                pad_tilt_deg=args.pad_tilt_deg,
                seed=args.seed,
                plant=plant,
                ins_backend=ins_backend,
            )
            gnc_runs.append(res)

    primary_gnc = gnc_runs[0] if gnc_runs else None
    write_trajectory_csv(args.csv, primary_gnc if primary_gnc is not None else orb)
    make_ascent_to_orbit_plot(nom, orb, args.plot, closed_loop=primary_gnc)
    if gnc_runs:
        make_gnc_diagnostics_plot(gnc_runs, args.gnc_plot)
        make_tvc_command_plot(gnc_runs, args.tvc_plot)

    if args.json_out:
        jpath = Path(args.json_out)
        jpath.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {"nominal": _summarize_run(nom), "orbital": _summarize_run(orb)}
        for r in gnc_runs:
            payload[f"gnc_{r['nav_filter']}"] = _summarize_gnc_run(r)
        jpath.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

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
        f"  Open-Loop Orbit ({orb['pitch_deg']:.2f} deg, {orb['coast_s']:.2f} s coast): "
        f"e={bo_orb['ecc']:.4f}, hp={bo_orb['hp_km']:.1f} km, ha={bo_orb['ha_km']:.1f} km, "
        f"{orb['n_orbits']:.2f} orbits, solve={orb['solve_ms']:.1f} ms"
    )
    for r in gnc_runs:
        bo = r["burnout_elements"]
        print(
            f"  Closed-Loop {r['nav_filter'].upper()} (LN200S + TR2S_LEO_LV, 5 Hz / ±15 deg TVC): "
            f"t_bo1={r['t_bo1']:.2f} s, coast={r['coast_s']:.2f} s, t_bo2={r['t_bo2']:.2f} s"
        )
        print(
            f"    Orbit: hp={bo['hp_km']:.1f} km x ha={bo['ha_km']:.1f} km, e={bo['ecc']:.5f}, "
            f"inc={bo['inc_deg']:.3f} deg, {r['n_orbits']:.2f} orbits, impacted={r['impacted']}"
        )
        print(
            f"    Nav RMSE: pos={r['nav_pos_rmse_m']:.2f} m (3σ={r['nav_pos_3sig_pct']:.1f}%), "
            f"vel={r['nav_vel_rmse_mps']:.3f} m/s, att={r['nav_att_rmse_deg']:.3f} deg | "
            f"peak TVC={r['max_tvc_deg']:.2f} deg, max q̄={r['max_qbar_kpa']:.1f} kPa, "
            f"GEMS={r['gems_peak_deg']:.1f} deg, sat=({r['sat_accel_count']},{r['sat_gyro_count']}), "
            f"ascent={r['ascent_wall_s']:.2f} s ({r['ascent_rtf']:.1f}x RT), "
            f"orbit={r['orbit_solve_ms']:.1f} ms, "
            f"total={r['total_s']:.2f} s ({r['solve_rtf']:.0f}x RT)"
        )


if __name__ == "__main__":
    main()
