"""Truth-side TVC nozzle actuator, LN-200S IMU, and TR-2S LEO GPS models.

All sensor positions are parameterized in Vehicle Reference System (VRS)
coordinates ``(x_aft, y_right, z_down)`` measured aft from the nose so sensors
mounted on the Stage 2 avionics ring remain physically stationary in ECI across
the 4.623662 m center-of-mass jump at staging.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# Exact two-stage vehicle constants from modelica/RocketSim/Vehicle/{Propulsion,MassProperties}.mo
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
        frac = float(np.clip((mass_kg - S2_M_EMPTY) / (S2_M_FULL - S2_M_EMPTY), 0.0, 1.0))
        return S2_XCG_EMPTY + (S2_XCG_FULL - S2_XCG_EMPTY) * frac
    frac = float(np.clip((mass_kg - S1_M_EMPTY) / (S1_M_FULL - S1_M_EMPTY), 0.0, 1.0))
    return S1_XCG_EMPTY + (S1_XCG_FULL - S1_XCG_EMPTY) * frac


def inertia_yy_kgm2(mass_kg: float, staged: bool) -> float:
    """Transverse moment of inertia Iyy = Izz [kg*m^2] matching MassProperties.mo."""
    if staged:
        frac = float(np.clip((mass_kg - S2_M_EMPTY) / (S2_M_FULL - S2_M_EMPTY), 0.0, 1.0))
        return S2_IYY_EMPTY + (S2_IYY_FULL - S2_IYY_EMPTY) * frac
    frac = float(np.clip((mass_kg - S1_M_EMPTY) / (S1_M_FULL - S1_M_EMPTY), 0.0, 1.0))
    return S1_IYY_EMPTY + (S1_IYY_FULL - S1_IYY_EMPTY) * frac


def nozzle_lever_arm_m(mass_kg: float, staged: bool) -> float:
    """Positive CM-to-nozzle moment arm L_tvc = x_noz - x_cm [m]."""
    x_noz = S2_XNOZ_VRS_M if staged else S1_XNOZ_VRS_M
    return x_noz - cm_x_vrs_m(mass_kg, staged)


def sensor_lever_arm_b(pos_vrs_m: tuple[float, float, float] | np.ndarray, mass_kg: float, staged: bool) -> np.ndarray:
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


def _skew(v: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# TVC Nozzle Actuator (5 Hz 1st-order LPF, ±15° max gimbal for both stages)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TVCActuatorSpec:
    cutoff_hz: float = 5.0
    max_gimbal_deg: float = 15.0
    cone_clamp: bool = True
    x_noz_s1_m: float = S1_XNOZ_VRS_M
    x_noz_s2_m: float = S2_XNOZ_VRS_M

    @property
    def omega_rad_s(self) -> float:
        return 2.0 * math.pi * self.cutoff_hz

    @property
    def max_gimbal_rad(self) -> float:
        return math.radians(self.max_gimbal_deg)


class TVCActuator:
    """Two-axis gimbaled-nozzle TVC actuator with 1st-order LPF and cone saturation."""

    def __init__(self, spec: TVCActuatorSpec | None = None) -> None:
        self.spec = TVCActuatorSpec() if spec is None else spec
        self.delta = np.zeros(2, dtype=np.float64)  # [delta_y, delta_z] achieved [rad]

    def reset(self) -> None:
        self.delta[:] = 0.0

    def clamp_angles(self, delta_rad: np.ndarray) -> np.ndarray:
        dy, dz = float(delta_rad[0]), float(delta_rad[1])
        lim = self.spec.max_gimbal_rad
        if self.spec.cone_clamp:
            mag = math.hypot(dy, dz)
            if mag > lim and mag > 0.0:
                scale = lim / mag
                return np.array([dy * scale, dz * scale], dtype=np.float64)
            return np.array([dy, dz], dtype=np.float64)
        return np.array([float(np.clip(dy, -lim, lim)), float(np.clip(dz, -lim, lim))], dtype=np.float64)

    def deriv(self, delta_cur: np.ndarray, delta_cmd_rad: np.ndarray) -> np.ndarray:
        cmd_sat = self.clamp_angles(delta_cmd_rad)
        return self.spec.omega_rad_s * (cmd_sat - delta_cur)

    def step_exact(self, delta_cmd_rad: np.ndarray, dt_s: float) -> np.ndarray:
        """Advance actuator state analytically across ``dt_s`` under zero-order hold."""
        cmd_sat = self.clamp_angles(delta_cmd_rad)
        alpha = math.exp(-self.spec.omega_rad_s * dt_s)
        self.delta = self.clamp_angles(cmd_sat + (self.delta - cmd_sat) * alpha)
        return self.delta.copy()

    def wrench(
        self,
        delta_rad: np.ndarray,
        thrust_n: float,
        mass_kg: float,
        staged: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return incremental ``(F_ctrl_b, M_ctrl_b)`` for unmodified RocketPlant6DOF.

        RocketPlant6DOF already adds axial ``+T`` along ``+x_b``, so ``F_ctrl_bx``
        carries the exact cosine thrust loss ``T * (cos(dy)*cos(dz) - 1)``.
        """
        if thrust_n <= 0.0:
            return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
        d = self.clamp_angles(delta_rad)
        dy, dz = float(d[0]), float(d[1])
        cy, sy = math.cos(dy), math.sin(dy)
        cz, sz = math.cos(dz), math.sin(dz)
        f_ctrl = np.array(
            [
                thrust_n * (cy * cz - 1.0),
                -thrust_n * cy * sz,
                thrust_n * sy,
            ],
            dtype=np.float64,
        )
        x_noz = self.spec.x_noz_s2_m if staged else self.spec.x_noz_s1_m
        l_tvc = x_noz - cm_x_vrs_m(mass_kg, staged)
        m_ctrl = np.array(
            [
                0.0,
                l_tvc * f_ctrl[2],
                -l_tvc * f_ctrl[1],
            ],
            dtype=np.float64,
        )
        return f_ctrl, m_ctrl


# ---------------------------------------------------------------------------
# LN-200S Space-Grade FOG IMU Model
# ---------------------------------------------------------------------------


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


class IMUModel:
    """Strapdown IMU truth generator with lever-arm kinematics and LN-200S errors."""

    def __init__(
        self,
        spec: IMUSpec | None = None,
        *,
        seed: int = 42,
        enable_noise: bool = True,
    ) -> None:
        self.spec = LN200S_SPEC if spec is None else spec
        self.enable_noise = enable_noise
        self._rng = np.random.default_rng(seed)
        self._c_sb = np.asarray(self.spec.C_sb, dtype=np.float64)
        self._c_bs = self._c_sb.T

        if enable_noise:
            self.b_g_turnon = self._rng.normal(0.0, self.spec.gyro_bias_repeat_rad_s, size=3)
            self.b_a_turnon = self._rng.normal(0.0, self.spec.accel_bias_repeat_mps2, size=3)
            self._m_g = self._build_calib_matrix(self.spec.gyro_sf_ppm, self.spec.gyro_misalign_mrad)
            self._m_a = self._build_calib_matrix(self.spec.accel_sf_ppm, self.spec.accel_misalign_mrad)
        else:
            self.b_g_turnon = np.zeros(3, dtype=np.float64)
            self.b_a_turnon = np.zeros(3, dtype=np.float64)
            self._m_g = np.eye(3, dtype=np.float64)
            self._m_a = np.eye(3, dtype=np.float64)

        self.b_g_drift = np.zeros(3, dtype=np.float64)
        self.b_a_drift = np.zeros(3, dtype=np.float64)
        self._last_t: float | None = None

    def _build_calib_matrix(self, sf_ppm: float, misalign_mrad: float) -> np.ndarray:
        sf = self._rng.normal(0.0, sf_ppm * 1e-6, size=3)
        ma = self._rng.normal(0.0, misalign_mrad * 1e-3, size=3)
        return np.eye(3, dtype=np.float64) + np.diag(sf) + _skew(ma)

    @property
    def gyro_bias_total(self) -> np.ndarray:
        return self.b_g_turnon + self.b_g_drift

    @property
    def accel_bias_total(self) -> np.ndarray:
        return self.b_a_turnon + self.b_a_drift

    def _advance_biases(self, dt_s: float) -> None:
        if not self.enable_noise or dt_s <= 0.0:
            return
        phi_g = math.exp(-dt_s / self.spec.gyro_bias_tau_s)
        sig_g = self.spec.gyro_bias_instab_rad_s * math.sqrt(max(0.0, 1.0 - phi_g * phi_g))
        self.b_g_drift = phi_g * self.b_g_drift + self._rng.normal(0.0, sig_g, size=3)

        phi_a = math.exp(-dt_s / self.spec.accel_bias_tau_s)
        sig_a = self.spec.accel_bias_instab_mps2 * math.sqrt(max(0.0, 1.0 - phi_a * phi_a))
        self.b_a_drift = phi_a * self.b_a_drift + self._rng.normal(0.0, sig_a, size=3)

    def true_specific_force_b(
        self,
        f_tot_b: np.ndarray,
        mass_kg: float,
        omega_b: np.ndarray,
        omega_dot_b: np.ndarray,
        staged: bool,
    ) -> np.ndarray:
        """Exact non-gravitational specific force at the IMU mount in body frame."""
        r_b = sensor_lever_arm_b(self.spec.pos_vrs_m, mass_kg, staged)
        f_cm = f_tot_b / mass_kg
        return f_cm + np.cross(omega_dot_b, r_b) + np.cross(omega_b, np.cross(omega_b, r_b))

    def sample(
        self,
        t_s: float,
        f_tot_b: np.ndarray,
        mass_kg: float,
        omega_b: np.ndarray,
        omega_dot_b: np.ndarray,
        staged: bool,
        dt_s: float | None = None,
    ) -> IMUReading:
        """Generate a strapdown IMU measurement at time ``t_s``."""
        if dt_s is None:
            dt_s = (1.0 / self.spec.rate_hz) if self._last_t is None else max(0.0, t_s - self._last_t)
        self._last_t = t_s
        self._advance_biases(dt_s)

        f_true_b = self.true_specific_force_b(f_tot_b, mass_kg, omega_b, omega_dot_b, staged)
        f_s = self._m_a @ (self._c_sb @ f_true_b) + self.accel_bias_total
        w_s = self._m_g @ (self._c_sb @ omega_b) + self.gyro_bias_total

        if self.enable_noise:
            fs = 1.0 / dt_s if dt_s > 0.0 else self.spec.rate_hz
            f_s = f_s + self._rng.normal(0.0, self.spec.accel_vrw_mps2_sqrthz * math.sqrt(fs), size=3)
            w_s = w_s + self._rng.normal(0.0, self.spec.gyro_arw_rad_s_sqrthz * math.sqrt(fs), size=3)

        f_lim = self.spec.accel_range_mps2
        w_lim = self.spec.gyro_range_rad_s
        sat_a = bool(np.any(np.abs(f_s) > f_lim))
        sat_g = bool(np.any(np.abs(w_s) > w_lim))
        f_s = np.clip(f_s, -f_lim, f_lim)
        w_s = np.clip(w_s, -w_lim, w_lim)

        return IMUReading(
            t_s=float(t_s),
            f_meas_b=self._c_bs @ f_s,
            omega_meas_b=self._c_bs @ w_s,
            saturated_accel=sat_a,
            saturated_gyro=sat_g,
        )


# ---------------------------------------------------------------------------
# TR-2S LEO Space-Grade Launch-Vehicle GNSS Receiver Model
# ---------------------------------------------------------------------------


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


class GPSModel:
    """Space-grade GPS antenna truth generator with lever-arm kinematics."""

    def __init__(
        self,
        spec: GPSSpec | None = None,
        *,
        seed: int = 137,
        enable_noise: bool = True,
    ) -> None:
        self.spec = TR2S_LEO_LV_SPEC if spec is None else spec
        self.enable_noise = enable_noise
        self._rng = np.random.default_rng(seed)
        if enable_noise:
            self._pos_bias = self._rng.normal(0.0, self.spec.pos_bias_sigma_m, size=3)
        else:
            self._pos_bias = np.zeros(3, dtype=np.float64)
        self._last_t: float | None = None

    def true_antenna_state_eci(
        self,
        r_cm_eci: np.ndarray,
        v_cm_eci: np.ndarray,
        q_ib: np.ndarray,
        omega_b: np.ndarray,
        mass_kg: float,
        staged: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact GPS antenna ECI position and velocity accounting for lever arm."""
        c_ib = quat_to_dcm(q_ib)
        r_b = sensor_lever_arm_b(self.spec.pos_vrs_m, mass_kg, staged)
        r_gps = r_cm_eci + c_ib @ r_b
        v_gps = v_cm_eci + c_ib @ np.cross(omega_b, r_b)
        return r_gps, v_gps

    def _in_blackout(self, t_s: float) -> bool:
        return any(t0 <= t_s <= t1 for t0, t1 in self.spec.blackout_windows)

    def sample(
        self,
        t_s: float,
        r_cm_eci: np.ndarray,
        v_cm_eci: np.ndarray,
        q_ib: np.ndarray,
        omega_b: np.ndarray,
        mass_kg: float,
        staged: bool,
    ) -> GPSReading:
        dt_s = (1.0 / self.spec.rate_hz) if self._last_t is None else max(0.0, t_s - self._last_t)
        self._last_t = t_s

        if self.enable_noise and dt_s > 0.0:
            phi = math.exp(-dt_s / self.spec.pos_bias_tau_s)
            sig = self.spec.pos_bias_sigma_m * math.sqrt(max(0.0, 1.0 - phi * phi))
            self._pos_bias = phi * self._pos_bias + self._rng.normal(0.0, sig, size=3)

        r_true, v_true = self.true_antenna_state_eci(r_cm_eci, v_cm_eci, q_ib, omega_b, mass_kg, staged)
        if self.enable_noise:
            r_meas = r_true + self._pos_bias + self._rng.normal(0.0, self.spec.pos_noise_m, size=3)
            v_meas = v_true + self._rng.normal(0.0, self.spec.vel_noise_mps, size=3)
        else:
            r_meas = r_true.copy()
            v_meas = v_true.copy()

        valid = not self._in_blackout(t_s)
        return GPSReading(t_s=float(t_s - self.spec.latency_s), r_gps_eci=r_meas, v_gps_eci=v_meas, valid=valid)
