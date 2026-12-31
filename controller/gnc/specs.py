"""Flight-software vehicle constants, sensor specs, and sensor reading types.

Truth-side TVC actuator, LN-200S IMU, and TR-2S LEO GPS models live in Modelica
under ``RocketModel/Hardware/`` and are composed into
``RocketModel.Plant.RocketPlant6DOF`` (compiled with ``enable_tvc/imu/gps = true``). This module holds only the shared
nominal constants, sensor profile dataclasses, reading payloads, and lightweight
kinematic helpers used by the flight software (G + N + C).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from common.quat import quat_norm, quat_to_dcm, skew3
from rocket_params import (
    DEFAULT_GPS_POS_VRS_M,
    DEFAULT_IMU_POS_VRS_M,
    DELTA_XCG_STAGE_M,
    G0_STD,
    S1_BURN_S,
    S1_ISP_S,
    S1_IXX_EMPTY,
    S1_IXX_FULL,
    S1_IYY_EMPTY,
    S1_IYY_FULL,
    S1_M_EMPTY,
    S1_M_FULL,
    S1_MDOT_KG_S,
    S1_THRUST_N,
    S1_XCG_EMPTY,
    S1_XCG_FULL,
    S1_XNOZ_VRS_M,
    S2_BURN_S,
    S2_ISP_S,
    S2_IXX_EMPTY,
    S2_IXX_FULL,
    S2_IYY_EMPTY,
    S2_IYY_FULL,
    S2_M_EMPTY,
    S2_M_FULL,
    S2_MDOT_KG_S,
    S2_THRUST_N,
    S2_XCG_EMPTY,
    S2_XCG_FULL,
    S2_XNOZ_VRS_M,
    VEHICLE_NESC,
    VEHICLE_RADIUS_M,
    get_vehicle_params,
)

__all__ = [
    "DEFAULT_GPS_POS_VRS_M",
    "DEFAULT_IMU_POS_VRS_M",
    "DELTA_XCG_STAGE_M",
    "G0_STD",
    "GPSReading",
    "GPSSpec",
    "GuidanceConfig",
    "IMUReading",
    "IMUSpec",
    "LN200S_SPEC",
    "NotchConfig",
    "S1_BURN_S",
    "S1_IXX_EMPTY",
    "S1_IXX_FULL",
    "S1_IYY_EMPTY",
    "S1_IYY_FULL",
    "S1_ISP_S",
    "S1_M_EMPTY",
    "S1_M_FULL",
    "S1_MDOT_KG_S",
    "S1_THRUST_N",
    "S1_XCG_EMPTY",
    "S1_XCG_FULL",
    "S1_XNOZ_VRS_M",
    "S2_BURN_S",
    "S2_IXX_EMPTY",
    "S2_IXX_FULL",
    "S2_IYY_EMPTY",
    "S2_IYY_FULL",
    "S2_ISP_S",
    "S2_M_EMPTY",
    "S2_M_FULL",
    "S2_MDOT_KG_S",
    "S2_THRUST_N",
    "S2_XCG_EMPTY",
    "S2_XCG_FULL",
    "S2_XNOZ_VRS_M",
    "TR2S_LEO_LV_SPEC",
    "TVCControlGains",
    "VEHICLE_RADIUS_M",
    "VehicleConfig",
    "cm_x_vrs_m",
    "get_vehicle_specs",
    "inertia_yy_kgm2",
    "initial_imu_state_from_cm",
    "nozzle_lever_arm_m",
    "quat_to_dcm",
    "sensor_lever_arm_b",
    "skew3",
]


def cm_x_vrs_m(mass_kg: float, staged: bool) -> float:
    """Longitudinal CM station aft of nose [m] matching MassProperties.mo."""
    if staged:
        frac = min(max((mass_kg - S2_M_EMPTY) / (S2_M_FULL - S2_M_EMPTY), 0.0), 1.0)
        return S2_XCG_EMPTY + (S2_XCG_FULL - S2_XCG_EMPTY) * frac
    frac = min(max((mass_kg - S1_M_EMPTY) / (S1_M_FULL - S1_M_EMPTY), 0.0), 1.0)
    return S1_XCG_EMPTY + (S1_XCG_FULL - S1_XCG_EMPTY) * frac


def inertia_yy_kgm2(mass_kg: float, staged: bool) -> float:
    """Transverse moment of inertia Iyy = Izz [kg*m^2] matching MassProperties.mo."""
    if staged:
        frac = min(max((mass_kg - S2_M_EMPTY) / (S2_M_FULL - S2_M_EMPTY), 0.0), 1.0)
        return S2_IYY_EMPTY + (S2_IYY_FULL - S2_IYY_EMPTY) * frac
    frac = min(max((mass_kg - S1_M_EMPTY) / (S1_M_FULL - S1_M_EMPTY), 0.0), 1.0)
    return S1_IYY_EMPTY + (S1_IYY_FULL - S1_IYY_EMPTY) * frac


def nozzle_lever_arm_m(mass_kg: float, staged: bool) -> float:
    """Positive CM-to-nozzle moment arm L_tvc = x_noz - x_cm [m]."""
    x_noz = S2_XNOZ_VRS_M if staged else S1_XNOZ_VRS_M
    return x_noz - cm_x_vrs_m(mass_kg, staged)


def sensor_lever_arm_b(
    pos_vrs_m: tuple[float, float, float] | np.ndarray,
    mass_kg: float,
    staged: bool,
) -> np.ndarray:
    """CM-to-sensor vector in aerospace body frame (+X fwd, +Y right, +Z down) [m]."""
    x_s, y_s, z_s = float(pos_vrs_m[0]), float(pos_vrs_m[1]), float(pos_vrs_m[2])
    return np.array([cm_x_vrs_m(mass_kg, staged) - x_s, y_s, z_s], dtype=np.float64)


_imu = VEHICLE_NESC["imu"]
_gps = VEHICLE_NESC["gps"]
_guid = VEHICLE_NESC["guidance"]
_ctrl = VEHICLE_NESC["control"]


@dataclass(frozen=True)
class IMUSpec:
    """Northrop Grumman LN-200S space-grade fiber-optic gyro IMU specification."""

    name: str = str(_imu["name"])
    pos_vrs_m: tuple[float, float, float] = DEFAULT_IMU_POS_VRS_M
    rate_hz: float = float(_imu["rate_hz"])
    # Gyroscope specs
    gyro_range_deg_s: float = float(_imu["gyro_range_deg_s"])
    gyro_arw_deg_sqrthr: float = float(_imu["gyro_arw_deg_sqrthr"])
    gyro_bias_repeat_deg_hr: float = float(_imu["gyro_bias_repeat_deg_hr"])
    gyro_bias_instab_deg_hr: float = float(_imu["gyro_bias_instab_deg_hr"])
    gyro_bias_tau_s: float = float(_imu["gyro_bias_tau_s"])
    gyro_sf_ppm: float = float(_imu["gyro_sf_ppm"])
    gyro_misalign_mrad: float = float(_imu["gyro_misalign_mrad"])
    # Accelerometer specs
    accel_range_g: float = float(_imu["accel_range_g"])
    accel_vrw_ug_sqrthz: float = float(_imu["accel_vrw_ug_sqrthz"])
    accel_bias_repeat_ug: float = float(_imu["accel_bias_repeat_ug"])
    accel_bias_instab_ug: float = float(_imu["accel_bias_instab_ug"])
    accel_bias_tau_s: float = float(_imu["accel_bias_tau_s"])
    accel_sf_ppm: float = float(_imu["accel_sf_ppm"])
    accel_misalign_mrad: float = float(_imu["accel_misalign_mrad"])
    # Optional sensor-frame mounting DCM (body -> sensor)
    C_sb: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))

    @property
    def gyro_arw_rad_s_sqrthz(self) -> float:
        return math.radians(self.gyro_arw_deg_sqrthr) / 60.0

    @property
    def gyro_bias_repeat_rad_s(self) -> float:
        return math.radians(self.gyro_bias_repeat_deg_hr) / 3600.0

    @property
    def gyro_bias_instab_rad_s(self) -> float:
        return math.radians(self.gyro_bias_instab_deg_hr) / 3600.0

    @property
    def gyro_range_rad_s(self) -> float:
        return math.radians(self.gyro_range_deg_s)

    @property
    def accel_vrw_mps2_sqrthz(self) -> float:
        return self.accel_vrw_ug_sqrthz * 1e-6 * G0_STD

    @property
    def accel_bias_repeat_mps2(self) -> float:
        return self.accel_bias_repeat_ug * 1e-6 * G0_STD

    @property
    def accel_bias_instab_mps2(self) -> float:
        return self.accel_bias_instab_ug * 1e-6 * G0_STD

    @property
    def accel_range_mps2(self) -> float:
        return self.accel_range_g * G0_STD


LN200S_SPEC = IMUSpec()


@dataclass(frozen=True)
class IMUReading:
    t_s: float
    f_meas_b: np.ndarray
    omega_meas_b: np.ndarray
    saturated_accel: bool = False
    saturated_gyro: bool = False


@dataclass(frozen=True)
class GPSSpec:
    """Javad TR-2S LEO space-grade launch-vehicle GNSS receiver profile."""

    name: str = str(_gps["name"])
    pos_vrs_m: tuple[float, float, float] = DEFAULT_GPS_POS_VRS_M
    rate_hz: float = float(_gps["rate_hz"])
    pos_noise_m: float = float(_gps["pos_noise_m"])
    pos_bias_sigma_m: float = float(_gps["pos_bias_sigma_m"])
    pos_bias_tau_s: float = float(_gps["pos_bias_tau_s"])
    vel_noise_mps: float = float(_gps["vel_noise_mps"])
    latency_s: float = float(_gps["latency_s"])
    blackout_windows: tuple[tuple[float, float], ...] = ()


TR2S_LEO_LV_SPEC = GPSSpec()


@dataclass(frozen=True)
class GPSReading:
    t_s: float
    r_gps_eci: np.ndarray
    v_gps_eci: np.ndarray
    valid: bool = True


@dataclass
class GuidanceConfig:
    target_alt_m: float = float(_guid["target_alt_m"])
    vertical_rise_s: float = float(_guid["vertical_rise_s"])
    kick_end_s: float = float(_guid["kick_end_s"])
    kick_bias_deg: float = float(_guid["kick_bias_deg"])
    s1_hold_before_bo_s: float = float(_guid["s1_hold_before_bo_s"])
    s1_apogee_trim_gain_deg_per_km: float = float(_guid["s1_apogee_trim_gain_deg_per_km"])
    s1_apogee_trim_max_deg: float = float(_guid["s1_apogee_trim_max_deg"])
    peg_freeze_tgo_s: float = float(_guid["peg_freeze_tgo_s"])
    max_gems_yaw_deg: float = float(_guid["max_gems_yaw_deg"])
    coast_trigger_override_s: float | None = None


@dataclass(frozen=True)
class TVCControlGains:
    kp_rad_s: float = float(_ctrl["kp_rad_s"])
    kd_rad_s: float = float(_ctrl["kd_rad_s"])
    max_slew_deg_s: float = float(_ctrl["max_slew_deg_s"])
    max_gimbal_deg: float = float(_ctrl["max_gimbal_deg"])


@dataclass(frozen=True)
class NotchConfig:
    enabled: bool = False
    f0_hz: float = 0.0
    bw_hz: float = 0.0
    depth_db: float = -30.0
    lpf_cutoff_hz: float = 0.0
    sample_rate_hz: float = 100.0


@dataclass(frozen=True)
class VehicleConfig:
    is_liquid: bool
    coast_s: float
    min_throttle: float
    max_axial_g: float
    max_q_throttle: float
    max_q_start_s: float
    max_q_end_s: float
    s1_m_full: float
    s1_m_empty: float
    s1_iyy_full: float
    s1_iyy_empty: float
    s1_xcg_full: float
    s1_xcg_empty: float
    s1_thrust_n: float
    s1_isp_s: float
    s1_mdot_kg_s: float
    s1_burn_s: float
    s1_x_noz_vrs_m: float
    s1_nozzle_area_m2: float
    s2_m_full: float
    s2_m_empty: float
    s2_iyy_full: float
    s2_iyy_empty: float
    s2_xcg_full: float
    s2_xcg_empty: float
    s2_thrust_n: float
    s2_isp_s: float
    s2_mdot_kg_s: float
    s2_burn_s: float
    s2_x_noz_vrs_m: float
    s2_nozzle_area_m2: float


def get_vehicle_specs(
    vehicle: str = "nesc",
    ctrl_rate_hz: float = 100.0,
) -> tuple[VehicleConfig, IMUSpec, GPSSpec, GuidanceConfig, TVCControlGains, NotchConfig]:
    """Build flight-software dataclasses from params/vehicle_<name>.toml."""
    vp = get_vehicle_params(vehicle)
    veh = vp["vehicle"]
    s1 = vp["stage1"]
    s2 = vp["stage2"]
    thr = vp.get("throttle", {})
    imu_d = vp["imu"]
    gps_d = vp["gps"]
    guid_d = vp["guidance"]
    ctrl_d = vp["control"]

    s1_mdot = float(s1["thrust_n"]) / (float(s1["isp_s"]) * G0_STD)
    s2_mdot = float(s2["thrust_n"]) / (float(s2["isp_s"]) * G0_STD)
    s1_burn = (float(s1["m_full_kg"]) - float(s1["m_empty_kg"])) / s1_mdot
    s2_burn = (float(s2["m_full_kg"]) - float(s2["m_empty_kg"])) / s2_mdot

    veh_cfg = VehicleConfig(
        is_liquid=bool(veh.get("is_liquid", False)),
        coast_s=float(veh["coast_duration_s"]),
        min_throttle=float(thr.get("min_throttle", 1.0)),
        max_axial_g=float(guid_d.get("max_axial_g", 0.0)),
        max_q_throttle=float(guid_d.get("max_q_throttle", 1.0)),
        max_q_start_s=float(guid_d.get("max_q_start_s", 0.0)),
        max_q_end_s=float(guid_d.get("max_q_end_s", 0.0)),
        s1_m_full=float(s1["m_full_kg"]),
        s1_m_empty=float(s1["m_empty_kg"]),
        s1_iyy_full=float(s1["iyy_full_kgm2"]),
        s1_iyy_empty=float(s1["iyy_empty_kgm2"]),
        s1_xcg_full=float(s1["xcg_full_m"]),
        s1_xcg_empty=float(s1["xcg_empty_m"]),
        s1_thrust_n=float(s1["thrust_n"]),
        s1_isp_s=float(s1["isp_s"]),
        s1_mdot_kg_s=s1_mdot,
        s1_burn_s=s1_burn,
        s1_x_noz_vrs_m=float(s1["x_noz_vrs_m"]),
        s1_nozzle_area_m2=float(s1.get("nozzle_area_m2", 0.0)),
        s2_m_full=float(s2["m_full_kg"]),
        s2_m_empty=float(s2["m_empty_kg"]),
        s2_iyy_full=float(s2["iyy_full_kgm2"]),
        s2_iyy_empty=float(s2["iyy_empty_kgm2"]),
        s2_xcg_full=float(s2["xcg_full_m"]),
        s2_xcg_empty=float(s2["xcg_empty_m"]),
        s2_thrust_n=float(s2["thrust_n"]),
        s2_isp_s=float(s2["isp_s"]),
        s2_mdot_kg_s=s2_mdot,
        s2_burn_s=s2_burn,
        s2_x_noz_vrs_m=float(s2["x_noz_vrs_m"]),
        s2_nozzle_area_m2=float(s2.get("nozzle_area_m2", 0.0)),
    )
    imu_spec = IMUSpec(
        name=str(imu_d["name"]),
        pos_vrs_m=tuple(float(v) for v in imu_d["pos_vrs_m"]),
        rate_hz=float(imu_d["rate_hz"]),
        gyro_range_deg_s=float(imu_d["gyro_range_deg_s"]),
        gyro_arw_deg_sqrthr=float(imu_d["gyro_arw_deg_sqrthr"]),
        gyro_bias_repeat_deg_hr=float(imu_d["gyro_bias_repeat_deg_hr"]),
        gyro_bias_instab_deg_hr=float(imu_d["gyro_bias_instab_deg_hr"]),
        gyro_bias_tau_s=float(imu_d["gyro_bias_tau_s"]),
        gyro_sf_ppm=float(imu_d["gyro_sf_ppm"]),
        gyro_misalign_mrad=float(imu_d["gyro_misalign_mrad"]),
        accel_range_g=float(imu_d["accel_range_g"]),
        accel_vrw_ug_sqrthz=float(imu_d["accel_vrw_ug_sqrthz"]),
        accel_bias_repeat_ug=float(imu_d["accel_bias_repeat_ug"]),
        accel_bias_instab_ug=float(imu_d["accel_bias_instab_ug"]),
        accel_bias_tau_s=float(imu_d["accel_bias_tau_s"]),
        accel_sf_ppm=float(imu_d["accel_sf_ppm"]),
        accel_misalign_mrad=float(imu_d["accel_misalign_mrad"]),
    )
    gps_spec = GPSSpec(
        name=str(gps_d["name"]),
        pos_vrs_m=tuple(float(v) for v in gps_d["pos_vrs_m"]),
        rate_hz=float(gps_d["rate_hz"]),
        pos_noise_m=float(gps_d["pos_noise_m"]),
        pos_bias_sigma_m=float(gps_d["pos_bias_sigma_m"]),
        pos_bias_tau_s=float(gps_d["pos_bias_tau_s"]),
        vel_noise_mps=float(gps_d["vel_noise_mps"]),
        latency_s=float(gps_d["latency_s"]),
    )
    guid_cfg = GuidanceConfig(
        target_alt_m=float(guid_d["target_alt_m"]),
        vertical_rise_s=float(guid_d["vertical_rise_s"]),
        kick_end_s=float(guid_d["kick_end_s"]),
        kick_bias_deg=float(guid_d["kick_bias_deg"]),
        s1_hold_before_bo_s=float(guid_d["s1_hold_before_bo_s"]),
        s1_apogee_trim_gain_deg_per_km=float(guid_d["s1_apogee_trim_gain_deg_per_km"]),
        s1_apogee_trim_max_deg=float(guid_d["s1_apogee_trim_max_deg"]),
        peg_freeze_tgo_s=float(guid_d["peg_freeze_tgo_s"]),
        max_gems_yaw_deg=float(guid_d["max_gems_yaw_deg"]),
    )
    ctrl_gains = TVCControlGains(
        kp_rad_s=float(ctrl_d["kp_rad_s"]),
        kd_rad_s=float(ctrl_d["kd_rad_s"]),
        max_slew_deg_s=float(ctrl_d["max_slew_deg_s"]),
        max_gimbal_deg=float(ctrl_d["max_gimbal_deg"]),
    )
    notch_cfg = NotchConfig(
        enabled=bool(ctrl_d.get("notch_enabled", False)),
        f0_hz=float(ctrl_d.get("notch_f0_s1_hz", 0.0)),
        bw_hz=float(ctrl_d.get("notch_bw_hz", 0.0)),
        depth_db=float(ctrl_d.get("notch_depth_db", -30.0)),
        lpf_cutoff_hz=float(ctrl_d.get("lpf_cutoff_hz", 0.0)),
        sample_rate_hz=float(ctrl_rate_hz),
    )
    return veh_cfg, imu_spec, gps_spec, guid_cfg, ctrl_gains, notch_cfg


def initial_imu_state_from_cm(
    r_cm0: np.ndarray,
    v_cm0: np.ndarray,
    q_ib0: np.ndarray,
    omega_b0: np.ndarray,
    mass_kg: float = S1_M_FULL,
    imu_pos_vrs_m: tuple[float, float, float] = DEFAULT_IMU_POS_VRS_M,
    vehicle_cfg: VehicleConfig | None = None,
) -> np.ndarray:
    """Compute exact 16-state initial IMU-origin filter state from launch-pad CM state."""
    c_ib = quat_to_dcm(q_ib0)
    if vehicle_cfg is None:
        r_imu_b = sensor_lever_arm_b(imu_pos_vrs_m, mass_kg, staged=False)
    else:
        frac = min(max((mass_kg - vehicle_cfg.s1_m_empty) / (vehicle_cfg.s1_m_full - vehicle_cfg.s1_m_empty), 0.0), 1.0)
        x_cm = vehicle_cfg.s1_xcg_empty + (vehicle_cfg.s1_xcg_full - vehicle_cfg.s1_xcg_empty) * frac
        r_imu_b = np.array([x_cm - float(imu_pos_vrs_m[0]), float(imu_pos_vrs_m[1]), float(imu_pos_vrs_m[2])], dtype=np.float64)
    r_imu0 = r_cm0 + c_ib @ r_imu_b
    v_imu0 = v_cm0 + c_ib @ np.cross(omega_b0, r_imu_b)
    return np.concatenate([r_imu0, v_imu0, quat_norm(q_ib0), np.zeros(6, dtype=np.float64)])

