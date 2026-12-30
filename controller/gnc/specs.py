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

# Exact two-stage vehicle constants from RocketModel/Vehicle/{Propulsion,MassProperties}.mo
G0_STD = 9.80665

S1_M_FULL = 314000.0
S1_M_EMPTY = 134000.0
S1_IXX_FULL = 353250.0
S1_IXX_EMPTY = 150750.0
S1_IYY_FULL = 33501637.473461
S1_IYY_EMPTY = 10886636.572139
S1_XCG_FULL = 16.918790
S1_XCG_EMPTY = 9.421642
S1_THRUST_N = 17000000.0
S1_ISP_S = 360.0
S1_MDOT_KG_S = S1_THRUST_N / (S1_ISP_S * G0_STD)
S1_BURN_S = (S1_M_FULL - S1_M_EMPTY) / S1_MDOT_KG_S
S1_XNOZ_VRS_M = 35.0

S2_M_FULL = 99000.0
S2_M_EMPTY = 19000.0
S2_IXX_FULL = 111375.0
S2_IXX_EMPTY = 21375.0
S2_IYY_FULL = 941063.762626
S2_IYY_EMPTY = 212384.868421
S2_XCG_FULL = 4.797980
S2_XCG_EMPTY = 3.947368
S2_THRUST_N = 5000000.0
S2_ISP_S = 390.0
S2_MDOT_KG_S = S2_THRUST_N / (S2_ISP_S * G0_STD)
S2_BURN_S = (S2_M_FULL - S2_M_EMPTY) / S2_MDOT_KG_S
S2_XNOZ_VRS_M = 10.0

DELTA_XCG_STAGE_M = S1_XCG_EMPTY - S2_XCG_FULL  # 4.623662 m forward CM shift at staging
VEHICLE_RADIUS_M = 1.5

DEFAULT_IMU_POS_VRS_M = (1.5, 0.0, 0.0)
DEFAULT_GPS_POS_VRS_M = (1.0, 0.0, -1.5)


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


def quat_to_dcm(q: np.ndarray) -> np.ndarray:
    """Scalar-first unit quaternion [w, x, y, z] -> C_ib (body -> ECI)."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def skew3(v: np.ndarray) -> np.ndarray:
    """Return 3x3 skew-symmetric cross-product matrix [v]_x."""
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class IMUSpec:
    """Northrop Grumman LN-200S space-grade fiber-optic gyro IMU specification."""

    name: str = "LN200S"
    pos_vrs_m: tuple[float, float, float] = DEFAULT_IMU_POS_VRS_M
    rate_hz: float = 200.0
    # Gyroscope specs
    gyro_range_deg_s: float = 1000.0
    gyro_arw_deg_sqrthr: float = 0.07
    gyro_bias_repeat_deg_hr: float = 1.0
    gyro_bias_instab_deg_hr: float = 0.15
    gyro_bias_tau_s: float = 3600.0
    gyro_sf_ppm: float = 100.0
    gyro_misalign_mrad: float = 0.1
    # Accelerometer specs
    accel_range_g: float = 40.0
    accel_vrw_ug_sqrthz: float = 35.0
    accel_bias_repeat_ug: float = 300.0
    accel_bias_instab_ug: float = 50.0
    accel_bias_tau_s: float = 3600.0
    accel_sf_ppm: float = 300.0
    accel_misalign_mrad: float = 0.1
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

    name: str = "TR2S_LEO_LV"
    pos_vrs_m: tuple[float, float, float] = DEFAULT_GPS_POS_VRS_M
    rate_hz: float = 5.0
    pos_noise_m: float = 1.5
    pos_bias_sigma_m: float = 1.0
    pos_bias_tau_s: float = 60.0
    vel_noise_mps: float = 0.05
    latency_s: float = 0.0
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
    target_alt_m: float = 370000.0
    vertical_rise_s: float = 2.0
    kick_end_s: float = 12.0
    kick_bias_deg: float = 19.5
    s1_hold_before_bo_s: float = 2.0
    s1_apogee_trim_gain_deg_per_km: float = 0.0
    s1_apogee_trim_max_deg: float = 3.0
    peg_freeze_tgo_s: float = 1.5
    max_gems_yaw_deg: float = 45.0
    coast_trigger_override_s: float | None = None


@dataclass(frozen=True)
class TVCControlGains:
    kp_rad_s: float = 1.8
    kd_rad_s: float = 5.0
    max_slew_deg_s: float = 50.0
    max_gimbal_deg: float = 15.0


def initial_imu_state_from_cm(
    r_cm0: np.ndarray,
    v_cm0: np.ndarray,
    q_ib0: np.ndarray,
    omega_b0: np.ndarray,
    mass_kg: float = S1_M_FULL,
    imu_pos_vrs_m: tuple[float, float, float] = DEFAULT_IMU_POS_VRS_M,
) -> np.ndarray:
    """Compute exact 16-state initial IMU-origin filter state from launch-pad CM state."""
    from controller.gnc.manifold import quat_norm

    c_ib = quat_to_dcm(q_ib0)
    r_imu_b = sensor_lever_arm_b(imu_pos_vrs_m, mass_kg, staged=False)
    r_imu0 = r_cm0 + c_ib @ r_imu_b
    v_imu0 = v_cm0 + c_ib @ np.cross(omega_b0, r_imu_b)
    return np.concatenate([r_imu0, v_imu0, quat_norm(q_ib0), np.zeros(6, dtype=np.float64)])

