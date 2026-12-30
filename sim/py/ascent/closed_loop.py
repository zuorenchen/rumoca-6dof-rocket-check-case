"""Closed-loop GNC ascent-to-orbit simulation (200 Hz RK4 + TVC + IMU/GPS + 8 h orbit)."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from controller.gnc import (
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
from sim.py.ascent.open_loop import orbital_elements_j2
from sim.py.hardware import (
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
from sim.py.ic_builder import J2_WGS84, MU_WGS84, RE_WGS84, build_eci_ic
from sim.py.plant_wrapper import CPlant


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
