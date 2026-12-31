"""ctypes bridge to the flight-computer-ready C99 GNC controller (build/libgnc_controller.so)."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from controller.gnc.manifold import GNCPhase, NavFilterKind, TVCCommand
from controller.gnc.specs import (
    LN200S_SPEC,
    TR2S_LEO_LV_SPEC,
    GPSReading,
    GPSSpec,
    GuidanceConfig,
    IMUReading,
    IMUSpec,
    NotchConfig,
    TVCControlGains,
    VehicleConfig,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_GNC_SO = REPO_ROOT / "build" / "libgnc_controller.so"

GNC_NX = 16
GNC_NE = 15
GNC_NU = 6
GNC_NZ = 6
GNC_UKF_NSIG = 31
GNC_INS_P_MAX = 64

GNC_FILTER_MEKF = 0
GNC_FILTER_UKF = 1


class _GNCIMUSpec(ctypes.Structure):
    _fields_ = [
        ("pos_vrs_m", ctypes.c_double * 3),
        ("rate_hz", ctypes.c_double),
        ("gyro_arw_deg_sqrthr", ctypes.c_double),
        ("gyro_bias_repeat_deg_hr", ctypes.c_double),
        ("gyro_bias_instab_deg_hr", ctypes.c_double),
        ("gyro_bias_tau_s", ctypes.c_double),
        ("gyro_sf_ppm", ctypes.c_double),
        ("gyro_misalign_mrad", ctypes.c_double),
        ("accel_vrw_ug_sqrthz", ctypes.c_double),
        ("accel_bias_repeat_ug", ctypes.c_double),
        ("accel_bias_instab_ug", ctypes.c_double),
        ("accel_bias_tau_s", ctypes.c_double),
        ("accel_sf_ppm", ctypes.c_double),
        ("accel_misalign_mrad", ctypes.c_double),
    ]


class _GNCGPSSpec(ctypes.Structure):
    _fields_ = [
        ("pos_vrs_m", ctypes.c_double * 3),
        ("rate_hz", ctypes.c_double),
        ("pos_noise_m", ctypes.c_double),
        ("pos_bias_sigma_m", ctypes.c_double),
        ("pos_bias_tau_s", ctypes.c_double),
        ("vel_noise_mps", ctypes.c_double),
        ("latency_s", ctypes.c_double),
    ]


class _GNCIMUReading(ctypes.Structure):
    _fields_ = [
        ("t_s", ctypes.c_double),
        ("f_meas_b", ctypes.c_double * 3),
        ("omega_meas_b", ctypes.c_double * 3),
        ("saturated_accel", ctypes.c_int),
        ("saturated_gyro", ctypes.c_int),
    ]


class _GNCGPSReading(ctypes.Structure):
    _fields_ = [
        ("t_s", ctypes.c_double),
        ("r_gps_eci", ctypes.c_double * 3),
        ("v_gps_eci", ctypes.c_double * 3),
        ("valid", ctypes.c_int),
    ]


class _GNCGuidanceConfig(ctypes.Structure):
    _fields_ = [
        ("target_alt_m", ctypes.c_double),
        ("vertical_rise_s", ctypes.c_double),
        ("kick_end_s", ctypes.c_double),
        ("kick_bias_deg", ctypes.c_double),
        ("s1_hold_before_bo_s", ctypes.c_double),
        ("s1_apogee_trim_gain_deg_per_km", ctypes.c_double),
        ("s1_apogee_trim_max_deg", ctypes.c_double),
        ("peg_freeze_tgo_s", ctypes.c_double),
        ("max_gems_yaw_deg", ctypes.c_double),
        ("has_coast_trigger_override", ctypes.c_int),
        ("coast_trigger_override_s", ctypes.c_double),
    ]


class _GNCControlGains(ctypes.Structure):
    _fields_ = [
        ("kp_rad_s", ctypes.c_double),
        ("kd_rad_s", ctypes.c_double),
        ("max_slew_deg_s", ctypes.c_double),
        ("max_gimbal_deg", ctypes.c_double),
    ]


class _GNCVehicleConfig(ctypes.Structure):
    _fields_ = [
        ("is_liquid", ctypes.c_int),
        ("coast_s", ctypes.c_double),
        ("min_throttle", ctypes.c_double),
        ("max_axial_g", ctypes.c_double),
        ("max_q_throttle", ctypes.c_double),
        ("max_q_start_s", ctypes.c_double),
        ("max_q_end_s", ctypes.c_double),
        ("s1_m_full", ctypes.c_double),
        ("s1_m_empty", ctypes.c_double),
        ("s1_iyy_full", ctypes.c_double),
        ("s1_iyy_empty", ctypes.c_double),
        ("s1_xcg_full", ctypes.c_double),
        ("s1_xcg_empty", ctypes.c_double),
        ("s1_thrust_n", ctypes.c_double),
        ("s1_isp_s", ctypes.c_double),
        ("s1_mdot_kg_s", ctypes.c_double),
        ("s1_burn_s", ctypes.c_double),
        ("s1_x_noz_vrs_m", ctypes.c_double),
        ("s1_nozzle_area_m2", ctypes.c_double),
        ("s2_m_full", ctypes.c_double),
        ("s2_m_empty", ctypes.c_double),
        ("s2_iyy_full", ctypes.c_double),
        ("s2_iyy_empty", ctypes.c_double),
        ("s2_xcg_full", ctypes.c_double),
        ("s2_xcg_empty", ctypes.c_double),
        ("s2_thrust_n", ctypes.c_double),
        ("s2_isp_s", ctypes.c_double),
        ("s2_mdot_kg_s", ctypes.c_double),
        ("s2_burn_s", ctypes.c_double),
        ("s2_x_noz_vrs_m", ctypes.c_double),
        ("s2_nozzle_area_m2", ctypes.c_double),
    ]


class _GNCBiquad(ctypes.Structure):
    _fields_ = [
        ("b0", ctypes.c_double),
        ("b1", ctypes.c_double),
        ("b2", ctypes.c_double),
        ("a1", ctypes.c_double),
        ("a2", ctypes.c_double),
        ("z1", ctypes.c_double),
        ("z2", ctypes.c_double),
    ]


class _GNCNotchConfig(ctypes.Structure):
    _fields_ = [
        ("enabled", ctypes.c_int),
        ("f0_hz", ctypes.c_double),
        ("bw_hz", ctypes.c_double),
        ("depth_db", ctypes.c_double),
        ("lpf_cutoff_hz", ctypes.c_double),
        ("sample_rate_hz", ctypes.c_double),
    ]


class _GNCTVCCommand(ctypes.Structure):
    _fields_ = [
        ("stage1_cmd", ctypes.c_double),
        ("stage2_cmd", ctypes.c_double),
        ("staged_cmd", ctypes.c_double),
        ("delta_cmd_rad", ctypes.c_double * 2),
        ("phase", ctypes.c_int),
        ("u_thrust_eci", ctypes.c_double * 3),
        ("psi_gems_rad", ctypes.c_double),
        ("throttle_cmd", ctypes.c_double),
    ]


class _GNCNavState(ctypes.Structure):
    _fields_ = [
        ("filter_kind", ctypes.c_int),
        ("imu_spec", _GNCIMUSpec),
        ("gps_spec", _GNCGPSSpec),
        ("vehicle", _GNCVehicleConfig),
        ("x", ctypes.c_double * GNC_NX),
        ("P", ctypes.c_double * (GNC_NE * GNC_NE)),
        ("chol", ctypes.c_double * (GNC_NE * GNC_NE)),
        ("chol_valid", ctypes.c_int),
        ("last_u", ctypes.c_double * GNC_NU),
        ("q_u_diag_ref", ctypes.c_double * GNC_NU),
        ("q_b_bg_dens", ctypes.c_double),
        ("q_b_ba_dens", ctypes.c_double),
        ("r_gps_diag", ctypes.c_double * GNC_NZ),
        ("dt_ref", ctypes.c_double),
        ("accel_sf_ma_var", ctypes.c_double),
        ("gyro_sf_ma_var", ctypes.c_double),
        ("p_base", ctypes.c_double * GNC_INS_P_MAX),
        ("p_len", ctypes.c_int),
        ("p_ca_len", ctypes.c_int),
        ("p_u_slots", ctypes.c_int * GNC_NU),
        ("y_r_gps_slot", ctypes.c_int),
        ("y_v_gps_slot", ctypes.c_int),
        ("ukf_scale", ctypes.c_double),
        ("ukf_wm", ctypes.c_double * GNC_UKF_NSIG),
        ("ukf_wc", ctypes.c_double * GNC_UKF_NSIG),
    ]


class _GNCGuidanceState(ctypes.Structure):
    _fields_ = [
        ("cfg", _GNCGuidanceConfig),
        ("vehicle", _GNCVehicleConfig),
        ("r_target", ctypes.c_double),
        ("v_circ_target", ctypes.c_double),
        ("nominal_dt_pre_s", ctypes.c_double),
        ("last_u_r", ctypes.c_double),
        ("last_psi", ctypes.c_double),
        ("gems_sign", ctypes.c_double),
        ("has_s2_hold_u_eci", ctypes.c_int),
        ("s2_hold_u_eci", ctypes.c_double * 3),
        ("rate_null_mode", ctypes.c_int),
        ("psi_gems_rad", ctypes.c_double),
        ("t_go_est", ctypes.c_double),
        ("seco_cmd", ctypes.c_int),
    ]


class _GNCAttitudeState(ctypes.Structure):
    _fields_ = [
        ("gains", _GNCControlGains),
        ("vehicle", _GNCVehicleConfig),
        ("notch", _GNCNotchConfig),
        ("notch_y", _GNCBiquad * 2),
        ("notch_z", _GNCBiquad * 2),
        ("max_slew_rad_s", ctypes.c_double),
        ("max_gimbal_rad", ctypes.c_double),
    ]


class _GNCEngineState(ctypes.Structure):
    _fields_ = [
        ("nav", _GNCNavState),
        ("guidance", _GNCGuidanceState),
        ("control", _GNCAttitudeState),
        ("vehicle", _GNCVehicleConfig),
        ("phase", ctypes.c_int),
        ("has_t_bo1", ctypes.c_int),
        ("t_bo1", ctypes.c_double),
        ("has_t_stage", ctypes.c_int),
        ("t_stage", ctypes.c_double),
        ("has_t_bo2", ctypes.c_int),
        ("t_bo2", ctypes.c_double),
        ("m_hat", ctypes.c_double),
        ("burnout_timer", ctypes.c_double),
        ("throttle_cmd", ctypes.c_double),
        ("ctrl_period", ctypes.c_double),
        ("guid_period", ctypes.c_double),
        ("last_ctrl_t", ctypes.c_double),
        ("last_guid_t", ctypes.c_double),
        ("u_t_cmd", ctypes.c_double * 3),
        ("delta_cmd", ctypes.c_double * 2),
        ("has_last_t", ctypes.c_int),
        ("last_t", ctypes.c_double),
    ]


_LIB_CACHE: dict[Path, ctypes.CDLL] = {}


def _load_gnc_lib(so_path: Path = DEFAULT_GNC_SO) -> ctypes.CDLL:
    resolved = Path(so_path).resolve()
    cached = _LIB_CACHE.get(resolved)
    if cached is not None:
        return cached
    if not resolved.exists():
        raise FileNotFoundError(
            f"C99 GNC library not found at {resolved}. Run `make gnc_controller` first."
        )
    lib = ctypes.CDLL(str(resolved))
    dptr = ctypes.POINTER(ctypes.c_double)
    lib.gnc_init.argtypes = [
        ctypes.POINTER(_GNCEngineState),
        dptr,
        ctypes.c_int,
        ctypes.POINTER(_GNCIMUSpec),
        ctypes.POINTER(_GNCGPSSpec),
        ctypes.POINTER(_GNCGuidanceConfig),
        ctypes.POINTER(_GNCControlGains),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        dptr,
    ]
    lib.gnc_init.restype = ctypes.c_int
    lib.gnc_init_ex.argtypes = [
        ctypes.POINTER(_GNCEngineState),
        dptr,
        ctypes.c_int,
        ctypes.POINTER(_GNCIMUSpec),
        ctypes.POINTER(_GNCGPSSpec),
        ctypes.POINTER(_GNCGuidanceConfig),
        ctypes.POINTER(_GNCControlGains),
        ctypes.POINTER(_GNCVehicleConfig),
        ctypes.POINTER(_GNCNotchConfig),
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        dptr,
    ]
    lib.gnc_init_ex.restype = ctypes.c_int
    lib.gnc_step.argtypes = [
        ctypes.POINTER(_GNCEngineState),
        ctypes.c_double,
        ctypes.POINTER(_GNCIMUReading),
        ctypes.POINTER(_GNCGPSReading),
        ctypes.POINTER(_GNCTVCCommand),
    ]
    lib.gnc_step.restype = ctypes.c_int
    lib.gnc_is_staged.argtypes = [ctypes.POINTER(_GNCEngineState)]
    lib.gnc_is_staged.restype = ctypes.c_int
    _LIB_CACHE[resolved] = lib
    return lib


def _pack_imu_spec(spec: IMUSpec) -> _GNCIMUSpec:
    c = _GNCIMUSpec()
    c.pos_vrs_m[0], c.pos_vrs_m[1], c.pos_vrs_m[2] = spec.pos_vrs_m
    c.rate_hz = spec.rate_hz
    c.gyro_arw_deg_sqrthr = spec.gyro_arw_deg_sqrthr
    c.gyro_bias_repeat_deg_hr = spec.gyro_bias_repeat_deg_hr
    c.gyro_bias_instab_deg_hr = spec.gyro_bias_instab_deg_hr
    c.gyro_bias_tau_s = spec.gyro_bias_tau_s
    c.gyro_sf_ppm = spec.gyro_sf_ppm
    c.gyro_misalign_mrad = spec.gyro_misalign_mrad
    c.accel_vrw_ug_sqrthz = spec.accel_vrw_ug_sqrthz
    c.accel_bias_repeat_ug = spec.accel_bias_repeat_ug
    c.accel_bias_instab_ug = spec.accel_bias_instab_ug
    c.accel_bias_tau_s = spec.accel_bias_tau_s
    c.accel_sf_ppm = spec.accel_sf_ppm
    c.accel_misalign_mrad = spec.accel_misalign_mrad
    return c


def _pack_gps_spec(spec: GPSSpec) -> _GNCGPSSpec:
    c = _GNCGPSSpec()
    c.pos_vrs_m[0], c.pos_vrs_m[1], c.pos_vrs_m[2] = spec.pos_vrs_m
    c.rate_hz = spec.rate_hz
    c.pos_noise_m = spec.pos_noise_m
    c.pos_bias_sigma_m = spec.pos_bias_sigma_m
    c.pos_bias_tau_s = spec.pos_bias_tau_s
    c.vel_noise_mps = spec.vel_noise_mps
    c.latency_s = spec.latency_s
    return c


def _pack_guidance_cfg(cfg: GuidanceConfig) -> _GNCGuidanceConfig:
    c = _GNCGuidanceConfig()
    c.target_alt_m = cfg.target_alt_m
    c.vertical_rise_s = cfg.vertical_rise_s
    c.kick_end_s = cfg.kick_end_s
    c.kick_bias_deg = cfg.kick_bias_deg
    c.s1_hold_before_bo_s = cfg.s1_hold_before_bo_s
    c.s1_apogee_trim_gain_deg_per_km = cfg.s1_apogee_trim_gain_deg_per_km
    c.s1_apogee_trim_max_deg = cfg.s1_apogee_trim_max_deg
    c.peg_freeze_tgo_s = cfg.peg_freeze_tgo_s
    c.max_gems_yaw_deg = cfg.max_gems_yaw_deg
    c.has_coast_trigger_override = 1 if cfg.coast_trigger_override_s is not None else 0
    c.coast_trigger_override_s = (
        0.0 if cfg.coast_trigger_override_s is None else float(cfg.coast_trigger_override_s)
    )
    return c


def _pack_control_gains(gains: TVCControlGains) -> _GNCControlGains:
    c = _GNCControlGains()
    c.kp_rad_s = gains.kp_rad_s
    c.kd_rad_s = gains.kd_rad_s
    c.max_slew_deg_s = gains.max_slew_deg_s
    c.max_gimbal_deg = gains.max_gimbal_deg
    return c


def _pack_vehicle_cfg(v: VehicleConfig) -> _GNCVehicleConfig:
    c = _GNCVehicleConfig()
    c.is_liquid = 1 if v.is_liquid else 0
    c.coast_s = v.coast_s
    c.min_throttle = v.min_throttle
    c.max_axial_g = v.max_axial_g
    c.max_q_throttle = v.max_q_throttle
    c.max_q_start_s = v.max_q_start_s
    c.max_q_end_s = v.max_q_end_s
    c.s1_m_full = v.s1_m_full
    c.s1_m_empty = v.s1_m_empty
    c.s1_iyy_full = v.s1_iyy_full
    c.s1_iyy_empty = v.s1_iyy_empty
    c.s1_xcg_full = v.s1_xcg_full
    c.s1_xcg_empty = v.s1_xcg_empty
    c.s1_thrust_n = v.s1_thrust_n
    c.s1_isp_s = v.s1_isp_s
    c.s1_mdot_kg_s = v.s1_mdot_kg_s
    c.s1_burn_s = v.s1_burn_s
    c.s1_x_noz_vrs_m = v.s1_x_noz_vrs_m
    c.s1_nozzle_area_m2 = v.s1_nozzle_area_m2
    c.s2_m_full = v.s2_m_full
    c.s2_m_empty = v.s2_m_empty
    c.s2_iyy_full = v.s2_iyy_full
    c.s2_iyy_empty = v.s2_iyy_empty
    c.s2_xcg_full = v.s2_xcg_full
    c.s2_xcg_empty = v.s2_xcg_empty
    c.s2_thrust_n = v.s2_thrust_n
    c.s2_isp_s = v.s2_isp_s
    c.s2_mdot_kg_s = v.s2_mdot_kg_s
    c.s2_burn_s = v.s2_burn_s
    c.s2_x_noz_vrs_m = v.s2_x_noz_vrs_m
    c.s2_nozzle_area_m2 = v.s2_nozzle_area_m2
    return c


def _pack_notch_cfg(n: NotchConfig) -> _GNCNotchConfig:
    c = _GNCNotchConfig()
    c.enabled = 1 if n.enabled else 0
    c.f0_hz = n.f0_hz
    c.bw_hz = n.bw_hz
    c.depth_db = n.depth_db
    c.lpf_cutoff_hz = n.lpf_cutoff_hz
    c.sample_rate_hz = n.sample_rate_hz
    return c


class _CNavView:
    """Zero-copy NumPy view over C99 ``GNCNavState`` estimate and covariance."""

    def __init__(self, c_nav: _GNCNavState) -> None:
        self.x = np.ctypeslib.as_array(c_nav.x)
        self.P = np.ctypeslib.as_array(c_nav.P).reshape((GNC_NE, GNC_NE))


class CAscentGNCController:
    """Python ``ctypes`` wrapper matching ``AscentGNCController`` backed by C99 flight code."""

    def __init__(
        self,
        x0_imu: np.ndarray,
        *,
        nav_filter: NavFilterKind = "mekf",
        imu_spec: IMUSpec = LN200S_SPEC,
        gps_spec: GPSSpec = TR2S_LEO_LV_SPEC,
        guidance_cfg: GuidanceConfig | None = None,
        control_gains: TVCControlGains | None = None,
        vehicle_cfg: VehicleConfig | None = None,
        notch_cfg: NotchConfig | None = None,
        dt_imu_s: float = 0.005,
        ctrl_rate_hz: float = 100.0,
        guid_rate_hz: float = 10.0,
        p0_cov: np.ndarray | None = None,
        so_path: Path = DEFAULT_GNC_SO,
    ) -> None:
        if nav_filter not in ("mekf", "ukf"):
            raise ValueError(f"nav_filter must be 'mekf' or 'ukf', got {nav_filter!r}")
        self.nav_filter_name: NavFilterKind = nav_filter
        self.imu_spec = imu_spec
        self.gps_spec = gps_spec

        self._lib = _load_gnc_lib(so_path)
        self._state = _GNCEngineState()
        self._state_ptr = ctypes.byref(self._state)
        self._imu_buf = _GNCIMUReading()
        self._imu_ptr = ctypes.byref(self._imu_buf)
        self._gps_buf = _GNCGPSReading()
        self._gps_ptr = ctypes.byref(self._gps_buf)
        self._cmd_buf = _GNCTVCCommand()
        self._cmd_ptr = ctypes.byref(self._cmd_buf)
        self._null_gps = ctypes.POINTER(_GNCGPSReading)()
        self._gnc_step = self._lib.gnc_step

        x0 = np.ascontiguousarray(x0_imu, dtype=np.float64)
        c_imu = _pack_imu_spec(imu_spec)
        c_gps = _pack_gps_spec(gps_spec)
        c_guid = _pack_guidance_cfg(GuidanceConfig() if guidance_cfg is None else guidance_cfg)
        c_ctrl = _pack_control_gains(TVCControlGains() if control_gains is None else control_gains)
        if vehicle_cfg is not None:
            c_veh = _pack_vehicle_cfg(vehicle_cfg)
            veh_ptr = ctypes.byref(c_veh)
        else:
            veh_ptr = ctypes.POINTER(_GNCVehicleConfig)()
        if notch_cfg is not None:
            c_notch = _pack_notch_cfg(notch_cfg)
            notch_ptr = ctypes.byref(c_notch)
        else:
            notch_ptr = ctypes.POINTER(_GNCNotchConfig)()
        if p0_cov is not None:
            p0 = np.ascontiguousarray(p0_cov, dtype=np.float64)
            p0_ptr = p0.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        else:
            p0_ptr = ctypes.POINTER(ctypes.c_double)()

        kind = GNC_FILTER_MEKF if nav_filter == "mekf" else GNC_FILTER_UKF
        if vehicle_cfg is None and notch_cfg is None:
            rc = self._lib.gnc_init(
                self._state_ptr,
                x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                kind,
                ctypes.byref(c_imu),
                ctypes.byref(c_gps),
                ctypes.byref(c_guid),
                ctypes.byref(c_ctrl),
                float(dt_imu_s),
                float(ctrl_rate_hz),
                float(guid_rate_hz),
                p0_ptr,
            )
        else:
            rc = self._lib.gnc_init_ex(
                self._state_ptr,
                x0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                kind,
                ctypes.byref(c_imu),
                ctypes.byref(c_gps),
                ctypes.byref(c_guid),
                ctypes.byref(c_ctrl),
                veh_ptr,
                notch_ptr,
                float(dt_imu_s),
                float(ctrl_rate_hz),
                float(guid_rate_hz),
                p0_ptr,
            )
        if rc != 0:
            raise RuntimeError(f"gnc_init failed with status {rc}")

        self.nav = _CNavView(self._state.nav)

    @property
    def phase(self) -> GNCPhase:
        return GNCPhase(self._state.phase)

    @property
    def staged(self) -> bool:
        return bool(self._lib.gnc_is_staged(self._state_ptr))

    @property
    def t_bo1(self) -> float | None:
        return float(self._state.t_bo1) if self._state.has_t_bo1 else None

    @property
    def t_stage(self) -> float | None:
        return float(self._state.t_stage) if self._state.has_t_stage else None

    @property
    def t_bo2(self) -> float | None:
        return float(self._state.t_bo2) if self._state.has_t_bo2 else None

    def step(
        self,
        t_s: float,
        imu: IMUReading,
        gps: GPSReading | None = None,
    ) -> TVCCommand:
        """Advance C99 G+N+C flight software from sensor readings only."""
        ib = self._imu_buf
        ib.t_s = imu.t_s
        f = imu.f_meas_b
        w = imu.omega_meas_b
        ib.f_meas_b[0] = f[0]
        ib.f_meas_b[1] = f[1]
        ib.f_meas_b[2] = f[2]
        ib.omega_meas_b[0] = w[0]
        ib.omega_meas_b[1] = w[1]
        ib.omega_meas_b[2] = w[2]
        ib.saturated_accel = 1 if imu.saturated_accel else 0
        ib.saturated_gyro = 1 if imu.saturated_gyro else 0

        if gps is not None and gps.valid:
            gb = self._gps_buf
            gb.t_s = gps.t_s
            rg = gps.r_gps_eci
            vg = gps.v_gps_eci
            gb.r_gps_eci[0] = rg[0]
            gb.r_gps_eci[1] = rg[1]
            gb.r_gps_eci[2] = rg[2]
            gb.v_gps_eci[0] = vg[0]
            gb.v_gps_eci[1] = vg[1]
            gb.v_gps_eci[2] = vg[2]
            gb.valid = 1
            gps_ptr = self._gps_ptr
        else:
            gps_ptr = self._null_gps

        rc = self._gnc_step(self._state_ptr, float(t_s), self._imu_ptr, gps_ptr, self._cmd_ptr)
        if rc != 0:
            raise RuntimeError(f"gnc_step failed with status {rc}")

        cb = self._cmd_buf
        return TVCCommand(
            stage1_cmd=cb.stage1_cmd,
            stage2_cmd=cb.stage2_cmd,
            staged_cmd=cb.staged_cmd,
            delta_cmd_rad=np.array([cb.delta_cmd_rad[0], cb.delta_cmd_rad[1]], dtype=np.float64),
            phase=GNCPhase(cb.phase),
            u_thrust_eci=np.array(
                [cb.u_thrust_eci[0], cb.u_thrust_eci[1], cb.u_thrust_eci[2]], dtype=np.float64
            ),
            psi_gems_rad=cb.psi_gems_rad,
            throttle_cmd=cb.throttle_cmd,
        )
