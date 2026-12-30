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
    "cm_x_vrs_m",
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


def initial_imu_state_from_cm(
    r_cm0: np.ndarray,
    v_cm0: np.ndarray,
    q_ib0: np.ndarray,
    omega_b0: np.ndarray,
    mass_kg: float = S1_M_FULL,
    imu_pos_vrs_m: tuple[float, float, float] = DEFAULT_IMU_POS_VRS_M,
) -> np.ndarray:
    """Compute exact 16-state initial IMU-origin filter state from launch-pad CM state."""
    c_ib = quat_to_dcm(q_ib0)
    r_imu_b = sensor_lever_arm_b(imu_pos_vrs_m, mass_kg, staged=False)
    r_imu0 = r_cm0 + c_ib @ r_imu_b
    v_imu0 = v_cm0 + c_ib @ np.cross(omega_b0, r_imu_b)
    return np.concatenate([r_imu0, v_imu0, quat_norm(q_ib0), np.zeros(6, dtype=np.float64)])

