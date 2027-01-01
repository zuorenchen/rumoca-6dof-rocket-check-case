"""Setup helpers, slot lookup, and hardware noise sampling for closed-loop ascent."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from common.quat import skew3
from controller.gnc import DEFAULT_GPS_POS_VRS_M, DEFAULT_IMU_POS_VRS_M, initial_imu_state_from_cm
from controller.gnc.specs import (
    LN200S_SPEC,
    S1_M_FULL,
    TR2S_LEO_LV_SPEC,
    GPSSpec,
    IMUSpec,
    VehicleConfig,
    get_vehicle_specs,
)
from sim.py.ic_builder import build_eci_ic
from sim.py.plant_wrapper import CPlant


def _opt_slot(lookup: Any, name: str) -> int:
    try:
        return int(lookup(name))
    except KeyError:
        return -1


def build_calib_matrix(rng: np.random.Generator, sf_ppm: float, misalign_mrad: float) -> np.ndarray:
    sf = rng.normal(0.0, sf_ppm * 1e-6, size=3)
    ma = rng.normal(0.0, misalign_mrad * 1e-3, size=3)
    return np.eye(3, dtype=np.float64) + np.diag(sf) + skew3(ma)


def gm_drive_scale(dt_s: float, tau_s: float, sigma: float) -> float:
    """Return constant-drive scale ``w = scale * z`` matching exact discrete Gauss-Markov step."""
    if dt_s <= 0.0 or tau_s <= 0.0 or sigma <= 0.0:
        return 0.0
    phi = math.exp(-dt_s / tau_s)
    sig_step = sigma * math.sqrt(max(0.0, 1.0 - phi * phi))
    denom = tau_s * (1.0 - phi)
    return sig_step / denom if denom > 0.0 else 0.0


def in_blackout(t_s: float, windows: tuple[tuple[float, float], ...]) -> bool:
    return any(t0 <= t_s <= t1 for t0, t1 in windows)


def set_vec3(p_work: np.ndarray, slots: tuple[int, int, int], val: np.ndarray) -> None:
    p_work[slots[0]] = val[0]
    p_work[slots[1]] = val[1]
    p_work[slots[2]] = val[2]


@dataclass(frozen=True)
class PlantSlots:
    """Cached parameter, state, and output slots for 25-state or 42-state RocketPlant6DOF."""

    s_s1: int
    s_s2: int
    s_st: int
    s_dcy: int
    s_dcz: int
    s_na: tuple[int, int, int]
    s_ng: tuple[int, int, int]
    s_wba: tuple[int, int, int]
    s_wbg: tuple[int, int, int]
    s_gnp: tuple[int, int, int]
    s_gnv: tuple[int, int, int]
    s_gwb: tuple[int, int, int]
    st_tvc: int
    st_bg: int
    st_ba: int
    st_bp: int
    st_m: int
    y_qbar: int
    y_alpha: int
    y_delta_eff: int
    y_imu_f: int
    y_imu_w: int
    y_sat_a: int
    y_sat_g: int
    y_bg_tot: int
    y_ba_tot: int
    y_gps_r: int
    y_gps_v: int
    # Optional liquid / slosh / flex slots (-1 when compiled out)
    s_thr_cmd: int = -1
    st_thr: int = -1
    st_slosh: tuple[int, ...] = ()
    st_flex: tuple[int, ...] = ()
    y_thr_eff: int = -1
    y_slosh_m1: int = -1
    y_slosh_m2: int = -1
    y_slosh_w1: int = -1
    y_slosh_w2: int = -1
    y_flex_f1: int = -1
    y_flex_f2: int = -1
    y_flex_wnose: int = -1
    y_f_thrust_x: int = -1
    y_imu_f_true: int = -1


def resolve_plant_slots(ascent_plant: CPlant) -> PlantSlots:
    p_slot = ascent_plant.p_slot
    y_slot = ascent_plant.y_slot
    slosh_names = (
        "slosh.qy1", "slosh.qdy1", "slosh.qz1", "slosh.qdz1",
        "slosh.qy2", "slosh.qdy2", "slosh.qz2", "slosh.qdz2",
    )
    flex_names = (
        "flex.eta_y1", "flex.etad_y1", "flex.eta_z1", "flex.etad_z1",
        "flex.eta_y2", "flex.etad_y2", "flex.eta_z2", "flex.etad_z2",
    )
    st_slosh = tuple(s for s in (_opt_slot(y_slot, n) for n in slosh_names) if s >= 0)
    st_flex = tuple(s for s in (_opt_slot(y_slot, n) for n in flex_names) if s >= 0)
    return PlantSlots(
        s_s1=p_slot("stage1_cmd"),
        s_s2=p_slot("stage2_cmd"),
        s_st=p_slot("staged_cmd"),
        s_dcy=p_slot("delta_cmd_y"),
        s_dcz=p_slot("delta_cmd_z"),
        s_na=(p_slot("imu_n_accel_sx"), p_slot("imu_n_accel_sy"), p_slot("imu_n_accel_sz")),
        s_ng=(p_slot("imu_n_gyro_sx"), p_slot("imu_n_gyro_sy"), p_slot("imu_n_gyro_sz")),
        s_wba=(p_slot("imu_w_ba_x"), p_slot("imu_w_ba_y"), p_slot("imu_w_ba_z")),
        s_wbg=(p_slot("imu_w_bg_x"), p_slot("imu_w_bg_y"), p_slot("imu_w_bg_z")),
        s_gnp=(p_slot("gps_n_pos_x"), p_slot("gps_n_pos_y"), p_slot("gps_n_pos_z")),
        s_gnv=(p_slot("gps_n_vel_x"), p_slot("gps_n_vel_y"), p_slot("gps_n_vel_z")),
        s_gwb=(p_slot("gps_w_bp_x"), p_slot("gps_w_bp_y"), p_slot("gps_w_bp_z")),
        st_tvc=y_slot("tvc.delta"),
        st_bg=y_slot("imu.b_g_drift"),
        st_ba=y_slot("imu.b_a_drift"),
        st_bp=y_slot("gps.b_pos"),
        st_m=y_slot("m"),
        y_qbar=y_slot("qbar_Pa"),
        y_alpha=y_slot("alpha_deg"),
        y_delta_eff=y_slot("tvc_delta_eff"),
        y_imu_f=y_slot("imu_f_meas_b"),
        y_imu_w=y_slot("imu_omega_meas_b"),
        y_sat_a=y_slot("imu_sat_accel"),
        y_sat_g=y_slot("imu_sat_gyro"),
        y_bg_tot=y_slot("imu_b_g_total"),
        y_ba_tot=y_slot("imu_b_a_total"),
        y_gps_r=y_slot("gps_r_meas_eci"),
        y_gps_v=y_slot("gps_v_meas_eci"),
        s_thr_cmd=_opt_slot(p_slot, "throttle_cmd"),
        st_thr=_opt_slot(y_slot, "throttle.thr_state"),
        st_slosh=st_slosh,
        st_flex=st_flex,
        y_thr_eff=_opt_slot(y_slot, "throttle_eff_out"),
        y_slosh_m1=_opt_slot(y_slot, "slosh_m_lox"),
        y_slosh_m2=_opt_slot(y_slot, "slosh_m_rp1"),
        y_slosh_w1=_opt_slot(y_slot, "slosh_omega_lox"),
        y_slosh_w2=_opt_slot(y_slot, "slosh_omega_rp1"),
        y_flex_f1=_opt_slot(y_slot, "flex_f1_hz"),
        y_flex_f2=_opt_slot(y_slot, "flex_f2_hz"),
        y_flex_wnose=_opt_slot(y_slot, "flex_w_nose"),
        y_f_thrust_x=_opt_slot(y_slot, "F_thrust_x"),
        y_imu_f_true=_opt_slot(y_slot, "imu_f_true_b"),
    )


def build_ascent_setup(
    *,
    ascent_plant: CPlant,
    dt_s: float,
    wind_e0_mps: float,
    wind_n0_mps: float,
    pad_tilt_deg: float,
    seed: int,
    enable_noise: bool,
    imu_pos_vrs_m: tuple[float, float, float] = DEFAULT_IMU_POS_VRS_M,
    gps_pos_vrs_m: tuple[float, float, float] = DEFAULT_GPS_POS_VRS_M,
    tvc_cutoff_hz: float,
    tvc_max_gimbal_deg: float,
    enable_tvc: bool,
    enable_imu: bool,
    enable_gps: bool,
    gps_latency_s: float,
    gps_blackout_windows: tuple[tuple[float, float], ...],
    vehicle: str = "nesc",
    vehicle_cfg: VehicleConfig | None = None,
    enable_throttle: bool = False,
    enable_slosh: bool = False,
    enable_flex: bool = False,
) -> dict[str, Any]:
    """Build sensor specs, RNG streams, initial states, parameter buffer, and noise scales."""
    if vehicle_cfg is None and vehicle != "nesc":
        vehicle_cfg, imu_def, gps_def, _, _, _ = get_vehicle_specs(vehicle)
    else:
        imu_def, gps_def = LN200S_SPEC, TR2S_LEO_LV_SPEC

    imu_spec = IMUSpec(name=imu_def.name, pos_vrs_m=imu_pos_vrs_m, rate_hz=1.0 / dt_s)
    gps_spec = GPSSpec(
        name=gps_def.name,
        pos_vrs_m=gps_pos_vrs_m,
        rate_hz=gps_def.rate_hz,
        latency_s=gps_latency_s,
        blackout_windows=gps_blackout_windows,
    )

    imu_rng = np.random.default_rng(seed)
    gps_rng = np.random.default_rng(seed + 95)
    if enable_noise:
        b_g_turnon = imu_rng.normal(0.0, imu_spec.gyro_bias_repeat_rad_s, size=3)
        b_a_turnon = imu_rng.normal(0.0, imu_spec.accel_bias_repeat_mps2, size=3)
        m_g = build_calib_matrix(imu_rng, imu_spec.gyro_sf_ppm, imu_spec.gyro_misalign_mrad)
        m_a = build_calib_matrix(imu_rng, imu_spec.accel_sf_ppm, imu_spec.accel_misalign_mrad)
        b_pos_start = gps_rng.normal(0.0, gps_spec.pos_bias_sigma_m, size=3)
    else:
        b_g_turnon = np.zeros(3, dtype=np.float64)
        b_a_turnon = np.zeros(3, dtype=np.float64)
        m_g = np.eye(3, dtype=np.float64)
        m_a = np.eye(3, dtype=np.float64)
        b_pos_start = np.zeros(3, dtype=np.float64)

    r0, v0, q0, w0 = build_eci_ic(
        0.0,
        0.0,
        0.0,
        (0.0, 0.0, -0.32808399),
        (0.0, 90.0 + pad_tilt_deg, 90.0),
        (0.0, 0.0, 0.0),
    )
    m0 = vehicle_cfg.s1_m_full if vehicle_cfg is not None else S1_M_FULL
    overrides: dict[str, Any] = {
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
    slots = resolve_plant_slots(ascent_plant)
    if slots.s_thr_cmd >= 0:
        overrides["throttle_cmd"] = 1.0
        overrides["throttle.enabled"] = 1.0 if enable_throttle else 0.0
    if slots.st_slosh:
        overrides["slosh.enabled"] = 1.0 if enable_slosh else 0.0
    if slots.st_flex:
        overrides["flex.enabled"] = 1.0 if enable_flex else 0.0

    p_base = ascent_plant.make_params(overrides)
    x = np.zeros(ascent_plant.n_state, dtype=np.float64)
    x[0:3] = r0
    x[3:6] = v0
    x[6:10] = q0
    x[10:13] = w0
    x[slots.st_m] = m0
    x[slots.st_bp : slots.st_bp + 3] = b_pos_start
    if slots.st_thr >= 0:
        x[slots.st_thr] = 1.0

    x0_imu = initial_imu_state_from_cm(
        r0, v0, q0, w0, mass_kg=m0, imu_pos_vrs_m=imu_pos_vrs_m, vehicle_cfg=vehicle_cfg
    )
    gps_div = max(1, round(imu_spec.rate_hz / gps_spec.rate_hz))
    gps_dt = gps_div * dt_s
    fs_imu = 1.0 / dt_s

    return {
        "imu_spec": imu_spec,
        "gps_spec": gps_spec,
        "imu_rng": imu_rng,
        "gps_rng": gps_rng,
        "r0": r0,
        "v0": v0,
        "q0": q0,
        "w0": w0,
        "m0": m0,
        "p_work": p_base.copy(),
        "slots": slots,
        "x": x,
        "x0_imu": x0_imu,
        "gps_div": gps_div,
        "imu_vrw_std": imu_spec.accel_vrw_mps2_sqrthz * math.sqrt(fs_imu),
        "imu_arw_std": imu_spec.gyro_arw_rad_s_sqrthz * math.sqrt(fs_imu),
        "imu_ba_scale": gm_drive_scale(dt_s, imu_spec.accel_bias_tau_s, imu_spec.accel_bias_instab_mps2),
        "imu_bg_scale": gm_drive_scale(dt_s, imu_spec.gyro_bias_tau_s, imu_spec.gyro_bias_instab_rad_s),
        "gps_bp_scale": gm_drive_scale(gps_dt, gps_spec.pos_bias_tau_s, gps_spec.pos_bias_sigma_m),
    }
