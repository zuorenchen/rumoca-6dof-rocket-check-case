"""Closed-loop GNC ascent-to-orbit simulation driven by Modelica AutonomousRocketPlant."""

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
    CAscentGNCController,
    GNCPhase,
    GuidanceConfig,
    NavFilterKind,
    RumocaINSBackend,
    TVCControlGains,
    boxminus,
    initial_imu_state_from_cm,
)
from controller.gnc.specs import (
    DELTA_XCG_STAGE_M,
    LN200S_SPEC,
    S1_M_EMPTY,
    S1_M_FULL,
    S2_M_EMPTY,
    S2_M_FULL,
    TR2S_LEO_LV_SPEC,
    GPSReading,
    GPSSpec,
    IMUReading,
    IMUSpec,
    quat_to_dcm,
    sensor_lever_arm_b,
    skew3,
)
from sim.py.ascent.open_loop import orbital_elements_j2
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


def _build_calib_matrix(rng: np.random.Generator, sf_ppm: float, misalign_mrad: float) -> np.ndarray:
    sf = rng.normal(0.0, sf_ppm * 1e-6, size=3)
    ma = rng.normal(0.0, misalign_mrad * 1e-3, size=3)
    return np.eye(3, dtype=np.float64) + np.diag(sf) + skew3(ma)


def _gm_drive_scale(dt_s: float, tau_s: float, sigma: float) -> float:
    """Return constant-drive scale ``w = scale * z`` matching exact discrete Gauss-Markov step."""
    if dt_s <= 0.0 or tau_s <= 0.0 or sigma <= 0.0:
        return 0.0
    phi = math.exp(-dt_s / tau_s)
    sig_step = sigma * math.sqrt(max(0.0, 1.0 - phi * phi))
    denom = tau_s * (1.0 - phi)
    return sig_step / denom if denom > 0.0 else 0.0


def _in_blackout(t_s: float, windows: tuple[tuple[float, float], ...]) -> bool:
    return any(t0 <= t_s <= t1 for t0, t1 in windows)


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
    ins_backend: RumocaINSBackend | None = None,
    log_decim: int = 20,
    dt_orbit: float = 10.0,
    stop_on_impact: bool = True,
    use_c_controller: bool = True,
) -> dict[str, Any]:
    """Run closed-loop GNC ascent (200 Hz RK4 on Modelica AutonomousRocketPlant) and 8 h orbit.

    Truth-side TVC actuator dynamics, LN-200S IMU kinematics/errors/saturation, and TR-2S LEO GPS
    kinematics/bias/noise all execute inside ``RocketModel.Plant.AutonomousRocketPlant``.
    By default the full flight-software controller (G+N+C) executes in pure C99 via
    ``CAscentGNCController`` (``build/libgnc_controller.so``), while the integrator and loop
    control remain in Python. Set ``use_c_controller=False`` to run the Python reference oracle.
    """
    if ascent_plant is None:
        ascent_plant = CPlant.from_build("autonomous_rocket")
    if plant is None:
        plant = CPlant.from_build("rocket")
    if not use_c_controller and ins_backend is None:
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

    # Sample one-time hardware turn-on parameters (matching LN-200S / TR-2S RNG streams)
    imu_rng = np.random.default_rng(seed)
    gps_rng = np.random.default_rng(seed + 95)
    if enable_noise:
        b_g_turnon = imu_rng.normal(0.0, imu_spec.gyro_bias_repeat_rad_s, size=3)
        b_a_turnon = imu_rng.normal(0.0, imu_spec.accel_bias_repeat_mps2, size=3)
        m_g = _build_calib_matrix(imu_rng, imu_spec.gyro_sf_ppm, imu_spec.gyro_misalign_mrad)
        m_a = _build_calib_matrix(imu_rng, imu_spec.accel_sf_ppm, imu_spec.accel_misalign_mrad)
        b_pos_start = gps_rng.normal(0.0, gps_spec.pos_bias_sigma_m, size=3)
    else:
        b_g_turnon = np.zeros(3, dtype=np.float64)
        b_a_turnon = np.zeros(3, dtype=np.float64)
        m_g = np.eye(3, dtype=np.float64)
        m_a = np.eye(3, dtype=np.float64)
        b_pos_start = np.zeros(3, dtype=np.float64)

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
    p_base = ascent_plant.make_params(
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
            "delta_cmd_y": 0.0,
            "delta_cmd_z": 0.0,
            "tvc.enabled": 1.0 if enable_tvc else 0.0,
            "tvc.cutoff_hz": tvc_cutoff_hz,
            "tvc.max_gimbal_deg": tvc_max_gimbal_deg,
            "tvc.cone_clamp": 1.0,
            "imu.enabled": 1.0 if enable_imu else 0.0,
            "imu.pos_vrs_m": imu_pos_vrs_m,
            "imu.C_sb": imu_spec.C_sb,
            "imu.M_a": m_a,
            "imu.M_g": m_g,
            "imu.b_a_turnon": b_a_turnon,
            "imu.b_g_turnon": b_g_turnon,
            "imu.accel_bias_tau_s": imu_spec.accel_bias_tau_s,
            "imu.gyro_bias_tau_s": imu_spec.gyro_bias_tau_s,
            "imu.accel_range_mps2": imu_spec.accel_range_mps2,
            "imu.gyro_range_rad_s": imu_spec.gyro_range_rad_s,
            "gps.enabled": 1.0 if enable_gps else 0.0,
            "gps.pos_vrs_m": gps_pos_vrs_m,
            "gps.pos_bias_tau_s": gps_spec.pos_bias_tau_s,
            "gps.b_pos_start": b_pos_start,
        }
    )
    p_work = p_base.copy()
    p_ptr = ascent_plant.dptr(p_work)

    # Dynamic parameter & input slots
    s_s1 = ascent_plant.p_slot("stage1_cmd")
    s_s2 = ascent_plant.p_slot("stage2_cmd")
    s_st = ascent_plant.p_slot("staged_cmd")
    s_dcy = ascent_plant.p_slot("delta_cmd_y")
    s_dcz = ascent_plant.p_slot("delta_cmd_z")
    s_na = (
        ascent_plant.p_slot("imu_n_accel_sx"),
        ascent_plant.p_slot("imu_n_accel_sy"),
        ascent_plant.p_slot("imu_n_accel_sz"),
    )
    s_ng = (
        ascent_plant.p_slot("imu_n_gyro_sx"),
        ascent_plant.p_slot("imu_n_gyro_sy"),
        ascent_plant.p_slot("imu_n_gyro_sz"),
    )
    s_wba = (
        ascent_plant.p_slot("imu_w_ba_x"),
        ascent_plant.p_slot("imu_w_ba_y"),
        ascent_plant.p_slot("imu_w_ba_z"),
    )
    s_wbg = (
        ascent_plant.p_slot("imu_w_bg_x"),
        ascent_plant.p_slot("imu_w_bg_y"),
        ascent_plant.p_slot("imu_w_bg_z"),
    )
    s_gnp = (
        ascent_plant.p_slot("gps_n_pos_x"),
        ascent_plant.p_slot("gps_n_pos_y"),
        ascent_plant.p_slot("gps_n_pos_z"),
    )
    s_gnv = (
        ascent_plant.p_slot("gps_n_vel_x"),
        ascent_plant.p_slot("gps_n_vel_y"),
        ascent_plant.p_slot("gps_n_vel_z"),
    )
    s_gwb = (
        ascent_plant.p_slot("gps_w_bp_x"),
        ascent_plant.p_slot("gps_w_bp_y"),
        ascent_plant.p_slot("gps_w_bp_z"),
    )

    # Dynamic state & output slots
    st_tvc = ascent_plant.y_slot("tvc.delta")
    st_bg = ascent_plant.y_slot("imu.b_g_drift")
    st_ba = ascent_plant.y_slot("imu.b_a_drift")
    st_bp = ascent_plant.y_slot("gps.b_pos")
    st_m = ascent_plant.y_slot("m")

    y_qbar = ascent_plant.y_slot("qbar_Pa")
    y_alpha = ascent_plant.y_slot("alpha_deg")
    y_delta_eff = ascent_plant.y_slot("tvc_delta_eff")
    y_imu_f = ascent_plant.y_slot("imu_f_meas_b")
    y_imu_w = ascent_plant.y_slot("imu_omega_meas_b")
    y_sat_a = ascent_plant.y_slot("imu_sat_accel")
    y_sat_g = ascent_plant.y_slot("imu_sat_gyro")
    y_bg_tot = ascent_plant.y_slot("imu_b_g_total")
    y_ba_tot = ascent_plant.y_slot("imu_b_a_total")
    y_gps_r = ascent_plant.y_slot("gps_r_meas_eci")
    y_gps_v = ascent_plant.y_slot("gps_v_meas_eci")

    # Initialize 25-state truth vector from Modelica plant
    x = np.zeros(ascent_plant.n_state, dtype=np.float64)
    x[0:3] = r0
    x[3:6] = v0
    x[6:10] = q0
    x[10:13] = w0
    x[st_m] = m0
    x[st_bp : st_bp + 3] = b_pos_start

    x0_imu = initial_imu_state_from_cm(r0, v0, q0, w0, mass_kg=m0, imu_pos_vrs_m=imu_pos_vrs_m)
    if use_c_controller:
        gnc: AscentGNCController | CAscentGNCController = CAscentGNCController(
            x0_imu,
            nav_filter=nav_filter,
            imu_spec=imu_spec,
            gps_spec=gps_spec,
            guidance_cfg=guidance_cfg,
            control_gains=control_gains,
            dt_imu_s=dt_s,
        )
    else:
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

    truth_phase = GNCPhase.S1_BURN
    truth_s1, truth_s2, truth_staged = 1.0, 0.0, 0.0
    truth_t_bo1: float | None = None
    truth_t_stage: float | None = None
    truth_t_bo2: float | None = None
    burnout_state: np.ndarray | None = None

    gps_div = max(1, round(imu_spec.rate_hz / gps_spec.rate_hz))
    gps_dt = gps_div * dt_s
    max_ascent_steps = math.ceil(600.0 / dt_s)

    # Precomputed noise scales
    fs_imu = 1.0 / dt_s
    imu_vrw_std = imu_spec.accel_vrw_mps2_sqrthz * math.sqrt(fs_imu)
    imu_arw_std = imu_spec.gyro_arw_rad_s_sqrthz * math.sqrt(fs_imu)
    imu_ba_scale = _gm_drive_scale(dt_s, imu_spec.accel_bias_tau_s, imu_spec.accel_bias_instab_mps2)
    imu_bg_scale = _gm_drive_scale(dt_s, imu_spec.gyro_bias_tau_s, imu_spec.gyro_bias_instab_rad_s)
    gps_bp_scale = _gm_drive_scale(gps_dt, gps_spec.pos_bias_tau_s, gps_spec.pos_bias_sigma_m)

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

    def _pack_14_state(x_full: np.ndarray) -> np.ndarray:
        out = np.empty(14, dtype=np.float64)
        out[0:13] = x_full[0:13]
        out[13] = x_full[st_m]
        return out

    def _log_snapshot(
        t_snap: float,
        x_snap: np.ndarray,
        y_snap: np.ndarray,
        phase_snap: GNCPhase,
        staged_snap: bool,
        cmd_snap: Any,
        delta_snap: np.ndarray,
        qbar_snap: float,
        aoa_snap: float,
    ) -> None:
        c_ib = quat_to_dcm(x_snap[6:10])
        r_imu_b = sensor_lever_arm_b(imu_pos_vrs_m, float(x_snap[st_m]), staged_snap)
        x_true_imu = np.concatenate(
            [
                x_snap[0:3] + c_ib @ r_imu_b,
                x_snap[3:6] + c_ib @ _cross3(x_snap[10:13], r_imu_b),
                _quat_norm_pos(x_snap[6:10]),
                y_snap[y_bg_tot : y_bg_tot + 3],
                y_snap[y_ba_tot : y_ba_tot + 3],
            ]
        )
        log_t.append(t_snap)
        log_x.append(_pack_14_state(x_snap))
        log_phase.append(int(phase_snap))
        log_delta_cmd.append(cmd_snap.delta_cmd_rad.copy())
        log_delta_act.append(delta_snap.copy())
        log_qbar.append(qbar_snap)
        log_aoa.append(aoa_snap)
        log_gems.append(math.degrees(cmd_snap.psi_gems_rad))
        log_nav_err.append(boxminus(gnc.nav.x, x_true_imu))
        log_nav_sig.append(np.sqrt(np.maximum(np.diag(gnc.nav.P), 0.0)))

    def _set_vec3(slots: tuple[int, int, int], val: np.ndarray) -> None:
        p_work[slots[0]] = val[0]
        p_work[slots[1]] = val[1]
        p_work[slots[2]] = val[2]

    t_wall0 = time.perf_counter()
    t_ascent0 = t_wall0
    impacted_ascent = False
    t_impact: float | None = None

    # Initial t = 0 sensor sample & command (zero-dt initialization)
    if enable_noise:
        _set_vec3(s_na, imu_rng.normal(0.0, imu_vrw_std, size=3))
        _set_vec3(s_ng, imu_rng.normal(0.0, imu_arw_std, size=3))
        _set_vec3(s_gnp, gps_rng.normal(0.0, gps_spec.pos_noise_m, size=3))
        _set_vec3(s_gnv, gps_rng.normal(0.0, gps_spec.vel_noise_mps, size=3))
    y0 = ascent_plant.refresh_ptr(0.0, x, p_ptr)
    imu_r0 = IMUReading(
        t_s=0.0,
        f_meas_b=y0[y_imu_f : y_imu_f + 3].copy(),
        omega_meas_b=y0[y_imu_w : y_imu_w + 3].copy(),
        saturated_accel=bool(y0[y_sat_a] > 0.5),
        saturated_gyro=bool(y0[y_sat_g] > 0.5),
    )
    gps_r0 = GPSReading(
        t_s=-gps_spec.latency_s,
        r_gps_eci=y0[y_gps_r : y_gps_r + 3].copy(),
        v_gps_eci=y0[y_gps_v : y_gps_v + 3].copy(),
        valid=not _in_blackout(0.0, gps_spec.blackout_windows),
    )
    cmd = gnc.step(0.0, imu_r0, gps_r0)
    _log_snapshot(
        0.0,
        x,
        y0,
        truth_phase,
        False,
        cmd,
        y0[y_delta_eff : y_delta_eff + 2].copy(),
        float(y0[y_qbar]) * 1e-3,
        float(y0[y_alpha]),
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
    imu_n_a0, imu_n_a1, imu_n_a2 = s_na
    imu_n_g0, imu_n_g1, imu_n_g2 = s_ng
    imu_w_a0, imu_w_a1, imu_w_a2 = s_wba
    imu_w_g0, imu_w_g1, imu_w_g2 = s_wbg
    gps_w_0, gps_w_1, gps_w_2 = s_gwb
    gps_np_0, gps_np_1, gps_np_2 = s_gnp
    gps_nv_0, gps_nv_1, gps_nv_2 = s_gnv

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
            x[3:6] += c_ib @ _cross3(x[10:13], dx_fwd)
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

        # Single coupled 4th-order RK4 step on Modelica AutonomousRocketPlant (25 states, zero alloc)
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
        qbar_kpa = float(y_mid[y_qbar]) * 1e-3
        aoa_deg = float(y_mid[y_alpha])
        sat_a = bool(y_mid[y_sat_a] > 0.5)
        sat_g = bool(y_mid[y_sat_g] > 0.5)
        imu_r = IMUReading(
            t_s=t_next,
            f_meas_b=y_mid[y_imu_f : y_imu_f + 3].copy(),
            omega_meas_b=y_mid[y_imu_w : y_imu_w + 3].copy(),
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
            burnout_state = _pack_14_state(x)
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
                r_gps_eci=y_end[y_gps_r : y_gps_r + 3].copy(),
                v_gps_eci=y_end[y_gps_v : y_gps_v + 3].copy(),
                valid=not _in_blackout(t_next, gps_spec.blackout_windows),
            )
        else:
            gps_r = None

        # Flight software step at t_next (consumes ONLY sensor readings)
        cmd = gnc.step(t_next, imu_r, gps_r)

        # Track peak diagnostics (read achieved TVC deflection from Modelica output)
        delta_eff_now = y_end[y_delta_eff : y_delta_eff + 2] if y_end is not None else x[st_tvc : st_tvc + 2]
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
            _log_snapshot(
                t_next,
                x,
                y_end,
                truth_phase,
                staged_end,
                cmd,
                y_end[y_delta_eff : y_delta_eff + 2],
                qbar_kpa,
                aoa_deg,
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

    t_asc = np.asarray(log_t, dtype=np.float64)
    x_asc = np.vstack(log_x)
    ph_asc = np.asarray(log_phase, dtype=np.int32)
    nav_err = np.vstack(log_nav_err)
    nav_sig = np.vstack(log_nav_sig)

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
