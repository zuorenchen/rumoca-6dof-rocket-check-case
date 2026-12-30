"""Closed-loop GNC ascent-to-orbit simulation driven by Modelica RocketPlant6DOF (25-state build)."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from common.quat import cross3, quat_to_dcm
from controller.gnc import (
    DEFAULT_GPS_POS_VRS_M,
    DEFAULT_IMU_POS_VRS_M,
    CAscentGNCController,
    GNCPhase,
    GuidanceConfig,
    NavFilterKind,
    TVCControlGains,
)
from controller.gnc.specs import (
    DELTA_XCG_STAGE_M,
    S1_M_EMPTY,
    S2_M_EMPTY,
    S2_M_FULL,
    GPSReading,
    IMUReading,
)
from sim.py.ascent.closed_loop_metrics import AscentLog, assemble_closed_loop_result
from sim.py.ascent.closed_loop_setup import build_ascent_setup, in_blackout, set_vec3
from sim.py.ic_builder import RE_WGS84
from sim.py.plant_wrapper import CPlant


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
    enable_tvc: bool = True,
    enable_imu: bool = True,
    enable_gps: bool = True,
    gps_latency_s: float = 0.0,
    gps_blackout_windows: tuple[tuple[float, float], ...] = (),
    guidance_cfg: GuidanceConfig | None = None,
    control_gains: TVCControlGains | None = None,
    plant: CPlant | None = None,
    ascent_plant: CPlant | None = None,
    log_decim: int = 20,
    dt_orbit: float = 10.0,
    stop_on_impact: bool = True,
) -> dict[str, Any]:
    """Run closed-loop GNC ascent (200 Hz RK4 on Modelica RocketPlant6DOF (25-state)) and 8 h orbit.

    Truth-side TVC actuator dynamics, LN-200S IMU kinematics/errors/saturation, and TR-2S LEO GPS
    kinematics/bias/noise all execute inside ``RocketModel.Plant.RocketPlant6DOF (25-state)``.
    The full flight-software controller (G+N+C) executes in pure C99 via
    ``CAscentGNCController`` (``build/libgnc_controller.so``), while the integrator and loop
    control remain in Python.
    """
    if ascent_plant is None:
        ascent_plant = CPlant.from_build("autonomous_rocket")
    if plant is None:
        plant = CPlant.from_build("rocket")

    if guidance_cfg is None:
        guidance_cfg = GuidanceConfig(target_alt_m=target_alt_km * 1e3)
    if control_gains is None:
        control_gains = TVCControlGains(max_gimbal_deg=tvc_max_gimbal_deg)

    setup = build_ascent_setup(
        ascent_plant=ascent_plant,
        dt_s=dt_s,
        wind_e0_mps=wind_e0_mps,
        wind_n0_mps=wind_n0_mps,
        pad_tilt_deg=pad_tilt_deg,
        seed=seed,
        enable_noise=enable_noise,
        imu_pos_vrs_m=imu_pos_vrs_m,
        gps_pos_vrs_m=gps_pos_vrs_m,
        tvc_cutoff_hz=tvc_cutoff_hz,
        tvc_max_gimbal_deg=tvc_max_gimbal_deg,
        enable_tvc=enable_tvc,
        enable_imu=enable_imu,
        enable_gps=enable_gps,
        gps_latency_s=gps_latency_s,
        gps_blackout_windows=gps_blackout_windows,
    )
    imu_spec = setup["imu_spec"]
    gps_spec = setup["gps_spec"]
    imu_rng = setup["imu_rng"]
    gps_rng = setup["gps_rng"]
    r0, v0, q0, w0, m0 = setup["r0"], setup["v0"], setup["q0"], setup["w0"], setup["m0"]
    p_work = setup["p_work"]
    p_ptr = ascent_plant.dptr(p_work)
    sl = setup["slots"]
    x = setup["x"]
    gps_div = setup["gps_div"]
    imu_vrw_std = setup["imu_vrw_std"]
    imu_arw_std = setup["imu_arw_std"]
    imu_ba_scale = setup["imu_ba_scale"]
    imu_bg_scale = setup["imu_bg_scale"]
    gps_bp_scale = setup["gps_bp_scale"]

    gnc = CAscentGNCController(
        setup["x0_imu"],
        nav_filter=nav_filter,
        imu_spec=imu_spec,
        gps_spec=gps_spec,
        guidance_cfg=guidance_cfg,
        control_gains=control_gains,
        dt_imu_s=dt_s,
    )

    truth_phase = GNCPhase.S1_BURN
    truth_s1, truth_s2, truth_staged = 1.0, 0.0, 0.0
    truth_t_bo1: float | None = None
    truth_t_stage: float | None = None
    truth_t_bo2: float | None = None
    burnout_state: np.ndarray | None = None

    max_ascent_steps = math.ceil(600.0 / dt_s)
    log = AscentLog(sl, imu_pos_vrs_m)
    sat_accel_count = 0
    sat_gyro_count = 0
    max_tvc_deg = 0.0
    max_qbar_kpa = 0.0
    max_aoa_deg = 0.0
    gems_peak_deg = 0.0

    t_wall0 = time.perf_counter()
    t_ascent0 = t_wall0
    impacted_ascent = False
    t_impact: float | None = None

    # Initial t = 0 sensor sample & command (zero-dt initialization)
    if enable_noise:
        set_vec3(p_work, sl.s_na, imu_rng.normal(0.0, imu_vrw_std, size=3))
        set_vec3(p_work, sl.s_ng, imu_rng.normal(0.0, imu_arw_std, size=3))
        set_vec3(p_work, sl.s_gnp, gps_rng.normal(0.0, gps_spec.pos_noise_m, size=3))
        set_vec3(p_work, sl.s_gnv, gps_rng.normal(0.0, gps_spec.vel_noise_mps, size=3))
    y0 = ascent_plant.refresh_ptr(0.0, x, p_ptr)
    imu_r0 = IMUReading(
        t_s=0.0,
        f_meas_b=y0[sl.y_imu_f : sl.y_imu_f + 3].copy(),
        omega_meas_b=y0[sl.y_imu_w : sl.y_imu_w + 3].copy(),
        saturated_accel=bool(y0[sl.y_sat_a] > 0.5),
        saturated_gyro=bool(y0[sl.y_sat_g] > 0.5),
    )
    gps_r0 = GPSReading(
        t_s=-gps_spec.latency_s,
        r_gps_eci=y0[sl.y_gps_r : sl.y_gps_r + 3].copy(),
        v_gps_eci=y0[sl.y_gps_v : sl.y_gps_v + 3].copy(),
        valid=not in_blackout(0.0, gps_spec.blackout_windows),
    )
    cmd = gnc.step(0.0, imu_r0, gps_r0)
    log.record(
        0.0,
        x,
        y0,
        truth_phase,
        False,
        cmd,
        y0[sl.y_delta_eff : sl.y_delta_eff + 2].copy(),
        float(y0[sl.y_qbar]) * 1e-3,
        float(y0[sl.y_alpha]),
        gnc.nav.x,
        gnc.nav.P,
    )

    n_st = ascent_plant.n_state
    x_mid_sample = np.empty(n_st, dtype=np.float64)
    k1 = np.empty(n_st, dtype=np.float64)
    k2 = np.empty(n_st, dtype=np.float64)
    k3 = np.empty(n_st, dtype=np.float64)
    k4 = np.empty(n_st, dtype=np.float64)
    x2 = np.empty(n_st, dtype=np.float64)
    x3 = np.empty(n_st, dtype=np.float64)
    x4 = np.empty(n_st, dtype=np.float64)
    k_acc = np.empty(n_st, dtype=np.float64)
    k1_ptr = ascent_plant.dptr(k1)
    k2_ptr = ascent_plant.dptr(k2)
    k3_ptr = ascent_plant.dptr(k3)
    k4_ptr = ascent_plant.dptr(k4)
    half_dt = 0.5 * dt_s
    dt_sixth = dt_s / 6.0
    re_sq = RE_WGS84 * RE_WGS84
    rhs_into_ptr = ascent_plant.rhs_into_ptr
    refresh_ptr = ascent_plant.refresh_ptr
    imu_n_a0, imu_n_a1, imu_n_a2 = sl.s_na
    imu_n_g0, imu_n_g1, imu_n_g2 = sl.s_ng
    imu_w_a0, imu_w_a1, imu_w_a2 = sl.s_wba
    imu_w_g0, imu_w_g1, imu_w_g2 = sl.s_wbg
    gps_w_0, gps_w_1, gps_w_2 = sl.s_gwb
    gps_np_0, gps_np_1, gps_np_2 = sl.s_gnp
    gps_nv_0, gps_nv_1, gps_nv_2 = sl.s_gnv
    s_s1, s_s2, s_st, s_dcy, s_dcz = sl.s_s1, sl.s_s2, sl.s_st, sl.s_dcy, sl.s_dcz
    st_tvc, st_bg, st_ba, st_m = sl.st_tvc, sl.st_bg, sl.st_ba, sl.st_m

    for k in range(max_ascent_steps):
        t = k * dt_s
        t_mid = t + half_dt
        t_next = t + dt_s

        # Truth-side physical staging command execution (GNC controls ignition time)
        if truth_phase == GNCPhase.COAST and cmd.staged_cmd > 0.5:
            truth_t_stage = t
            dx_fwd = np.array([DELTA_XCG_STAGE_M, 0.0, 0.0], dtype=np.float64)
            c_ib = quat_to_dcm(x[6:10])
            x[0:3] += c_ib @ dx_fwd
            x[3:6] += c_ib @ cross3(x[10:13], dx_fwd)
            x[st_m] = S2_M_FULL
            x[st_tvc : st_tvc + 2] = 0.0
            truth_s1, truth_s2, truth_staged = 0.0, 1.0, 1.0
            truth_phase = GNCPhase.S2_BURN

        # Update piecewise-constant Gauss-Markov bias driving rates inside Modelica
        if enable_noise:
            wbg = imu_rng.normal(0.0, imu_bg_scale, size=3)
            wba = imu_rng.normal(0.0, imu_ba_scale, size=3)
            p_work[imu_w_g0], p_work[imu_w_g1], p_work[imu_w_g2] = wbg[0], wbg[1], wbg[2]
            p_work[imu_w_a0], p_work[imu_w_a1], p_work[imu_w_a2] = wba[0], wba[1], wba[2]
            if k % gps_div == 0:
                gwb = gps_rng.normal(0.0, gps_bp_scale, size=3)
                p_work[gps_w_0], p_work[gps_w_1], p_work[gps_w_2] = gwb[0], gwb[1], gwb[2]
        else:
            p_work[imu_w_g0] = p_work[imu_w_g1] = p_work[imu_w_g2] = 0.0
            p_work[imu_w_a0] = p_work[imu_w_a1] = p_work[imu_w_a2] = 0.0
            p_work[gps_w_0] = p_work[gps_w_1] = p_work[gps_w_2] = 0.0

        # Apply flight-software commands to Modelica plant inputs
        p_work[s_s1] = truth_s1
        p_work[s_s2] = truth_s2
        p_work[s_st] = truth_staged
        p_work[s_dcy] = float(cmd.delta_cmd_rad[0])
        p_work[s_dcz] = float(cmd.delta_cmd_rad[1])

        # Single coupled 4th-order RK4 step on Modelica RocketPlant6DOF (25 states, zero alloc)
        rhs_into_ptr(t, x, p_ptr, k1_ptr)
        np.multiply(k1, half_dt, out=x2)
        x2 += x
        rhs_into_ptr(t_mid, x2, p_ptr, k2_ptr)
        np.multiply(k2, half_dt, out=x3)
        x3 += x
        rhs_into_ptr(t_mid, x3, p_ptr, k3_ptr)
        np.multiply(k3, dt_s, out=x4)
        x4 += x
        rhs_into_ptr(t_next, x4, p_ptr, k4_ptr)

        np.add(k2, k3, out=k_acc)
        k_acc *= 2.0
        k_acc += k1
        k_acc += k4
        k_acc *= dt_sixth
        x += k_acc
        qw, qx, qy, qz = float(x[6]), float(x[7]), float(x[8]), float(x[9])
        qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        if qn < 1e-15:
            x[6], x[7], x[8], x[9] = 1.0, 0.0, 0.0, 0.0
        else:
            qinv = -1.0 / qn if qw < 0.0 else 1.0 / qn
            x[6], x[7], x[8], x[9] = qw * qinv, qx * qinv, qy * qinv, qz * qinv

        # Sample IMU (200 Hz, midpoint dynamics with updated t_next biases) directly from Modelica
        if enable_noise:
            na = imu_rng.normal(0.0, imu_vrw_std, size=3)
            ng = imu_rng.normal(0.0, imu_arw_std, size=3)
            p_work[imu_n_a0], p_work[imu_n_a1], p_work[imu_n_a2] = na[0], na[1], na[2]
            p_work[imu_n_g0], p_work[imu_n_g1], p_work[imu_n_g2] = ng[0], ng[1], ng[2]
        else:
            p_work[imu_n_a0] = p_work[imu_n_a1] = p_work[imu_n_a2] = 0.0
            p_work[imu_n_g0] = p_work[imu_n_g1] = p_work[imu_n_g2] = 0.0
        x_mid_sample[:] = x3
        x_mid_sample[st_bg : st_bg + 3] = x[st_bg : st_bg + 3]
        x_mid_sample[st_ba : st_ba + 3] = x[st_ba : st_ba + 3]
        y_mid = refresh_ptr(t_mid, x_mid_sample, p_ptr)
        qbar_kpa = float(y_mid[sl.y_qbar]) * 1e-3
        aoa_deg = float(y_mid[sl.y_alpha])
        sat_a = bool(y_mid[sl.y_sat_a] > 0.5)
        sat_g = bool(y_mid[sl.y_sat_g] > 0.5)
        imu_r = IMUReading(
            t_s=t_next,
            f_meas_b=y_mid[sl.y_imu_f : sl.y_imu_f + 3].copy(),
            omega_meas_b=y_mid[sl.y_imu_w : sl.y_imu_w + 3].copy(),
            saturated_accel=sat_a,
            saturated_gyro=sat_g,
        )
        if sat_a:
            sat_accel_count += 1
        if sat_g:
            sat_gyro_count += 1

        # Truth-side solid grain depletion burnout at t_next
        burnout_s2_now = False
        if truth_phase == GNCPhase.S1_BURN and x[st_m] <= S1_M_EMPTY:
            x[st_m] = S1_M_EMPTY
            x[st_tvc : st_tvc + 2] = 0.0
            truth_s1 = 0.0
            truth_t_bo1 = t_next
            truth_phase = GNCPhase.COAST
        elif truth_phase == GNCPhase.S2_BURN and x[st_m] <= S2_M_EMPTY:
            x[st_m] = S2_M_EMPTY
            x[st_tvc : st_tvc + 2] = 0.0
            truth_s2 = 0.0
            truth_t_bo2 = t_next
            truth_phase = GNCPhase.ORBIT
            burnout_state = log.pack_14_state(x)
            burnout_s2_now = True

        staged_end = truth_staged > 0.5
        need_gps = (k + 1) % gps_div == 0
        need_log = ((k + 1) % log_decim == 0) or burnout_s2_now

        y_end: np.ndarray | None = None
        if need_gps or need_log:
            if need_gps and enable_noise:
                gnp = gps_rng.normal(0.0, gps_spec.pos_noise_m, size=3)
                gnv = gps_rng.normal(0.0, gps_spec.vel_noise_mps, size=3)
                p_work[gps_np_0], p_work[gps_np_1], p_work[gps_np_2] = gnp[0], gnp[1], gnp[2]
                p_work[gps_nv_0], p_work[gps_nv_1], p_work[gps_nv_2] = gnv[0], gnv[1], gnv[2]
            elif need_gps:
                p_work[gps_np_0] = p_work[gps_np_1] = p_work[gps_np_2] = 0.0
                p_work[gps_nv_0] = p_work[gps_nv_1] = p_work[gps_nv_2] = 0.0
            p_work[s_s1] = truth_s1
            p_work[s_s2] = truth_s2
            p_work[s_st] = truth_staged
            y_end = refresh_ptr(t_next, x, p_ptr)

        if need_gps:
            assert y_end is not None
            gps_r: GPSReading | None = GPSReading(
                t_s=float(t_next - gps_spec.latency_s),
                r_gps_eci=y_end[sl.y_gps_r : sl.y_gps_r + 3].copy(),
                v_gps_eci=y_end[sl.y_gps_v : sl.y_gps_v + 3].copy(),
                valid=not in_blackout(t_next, gps_spec.blackout_windows),
            )
        else:
            gps_r = None

        cmd = gnc.step(t_next, imu_r, gps_r)

        delta_eff_now = y_end[sl.y_delta_eff : sl.y_delta_eff + 2] if y_end is not None else x[st_tvc : st_tvc + 2]
        tvc_mag_deg = math.degrees(math.hypot(float(delta_eff_now[0]), float(delta_eff_now[1])))
        if tvc_mag_deg > max_tvc_deg:
            max_tvc_deg = tvc_mag_deg
        if qbar_kpa > max_qbar_kpa:
            max_qbar_kpa = qbar_kpa
        if truth_phase == GNCPhase.S1_BURN and t_next > 10.0:
            a_abs = abs(aoa_deg)
            if a_abs > max_aoa_deg:
                max_aoa_deg = a_abs
        g_abs = abs(math.degrees(cmd.psi_gems_rad))
        if g_abs > gems_peak_deg:
            gems_peak_deg = g_abs

        if need_log:
            assert y_end is not None
            log.record(
                t_next,
                x,
                y_end,
                truth_phase,
                staged_end,
                cmd,
                y_end[sl.y_delta_eff : sl.y_delta_eff + 2],
                qbar_kpa,
                aoa_deg,
                gnc.nav.x,
                gnc.nav.P,
            )

        if burnout_s2_now:
            break

        if stop_on_impact and t_next > 10.0:
            rx_i, ry_i, rz_i = float(x[0]), float(x[1]), float(x[2])
            if (rx_i * rx_i + ry_i * ry_i + rz_i * rz_i) < re_sq:
                impacted_ascent = True
                t_impact = t_next
                break

    ascent_wall_s = time.perf_counter() - t_ascent0
    t_asc = np.asarray(log.t, dtype=np.float64)
    x_asc = np.vstack(log.x)
    ph_asc = np.asarray(log.phase, dtype=np.int32)

    # Long-horizon 8 h orbital continuation via DOP853 on unmodified 14-state RocketPlant6DOF
    impacted = impacted_ascent
    t_orb_arr = np.empty(0, dtype=np.float64)
    x_orb_arr = np.empty((0, 14), dtype=np.float64)
    orbit_solve_s = 0.0
    if burnout_state is not None and not impacted_ascent and t_asc[-1] < t_end:
        p_orb = plant.make_params(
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
                "stage1_cmd": 0.0,
                "stage2_cmd": 0.0,
                "staged_cmd": 1.0,
                "F_ctrl_bx": 0.0,
                "F_ctrl_by": 0.0,
                "F_ctrl_bz": 0.0,
                "M_ctrl_bx": 0.0,
                "M_ctrl_by": 0.0,
                "M_ctrl_bz": 0.0,
            }
        )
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
    return assemble_closed_loop_result(
        nav_filter=nav_filter,
        imu_spec=imu_spec,
        gps_spec=gps_spec,
        target_alt_km=target_alt_km,
        wind_e0_mps=wind_e0_mps,
        wind_n0_mps=wind_n0_mps,
        pad_tilt_deg=pad_tilt_deg,
        t_end=t_end,
        log=log,
        t_asc=t_asc,
        x_asc=x_asc,
        ph_asc=ph_asc,
        t_orb_arr=t_orb_arr,
        x_orb_arr=x_orb_arr,
        burnout_state=burnout_state,
        truth_t_bo1=truth_t_bo1,
        truth_t_stage=truth_t_stage,
        truth_t_bo2=truth_t_bo2,
        impacted=impacted,
        t_impact=t_impact,
        ascent_wall_s=ascent_wall_s,
        orbit_solve_s=orbit_solve_s,
        total_s=total_s,
        max_tvc_deg=max_tvc_deg,
        max_qbar_kpa=max_qbar_kpa,
        max_aoa_deg=max_aoa_deg,
        gems_peak_deg=gems_peak_deg,
        sat_accel_count=sat_accel_count,
        sat_gyro_count=sat_gyro_count,
    )
