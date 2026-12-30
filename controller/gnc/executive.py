"""Integrated GNC flight-software executive (G + N + C)."""

from __future__ import annotations

import numpy as np

from controller.gnc.attitude import TVCAttitudeController, TVCControlGains
from controller.gnc.filters import ErrorStateMEKF, ManifoldUKF, _BaseINSFilter
from controller.gnc.guidance import AscentGuidance, GuidanceConfig
from controller.gnc.ins_backend import RumocaINSBackend
from controller.gnc.manifold import GNCPhase, NavFilterKind, TVCCommand, quat_norm
from controller.gnc.specs import (
    DEFAULT_IMU_POS_VRS_M,
    G0_STD,
    LN200S_SPEC,
    S1_M_FULL,
    S1_MDOT_KG_S,
    S1_THRUST_N,
    S2_M_EMPTY,
    S2_M_FULL,
    S2_MDOT_KG_S,
    S2_THRUST_N,
    TR2S_LEO_LV_SPEC,
    GPSReading,
    GPSSpec,
    IMUReading,
    IMUSpec,
    quat_to_dcm,
    sensor_lever_arm_b,
)


class AscentGNCController:
    """Integrated G + N + C flight computer consuming only IMU and GPS readings."""

    def __init__(
        self,
        x0_imu: np.ndarray,
        *,
        nav_filter: NavFilterKind = "mekf",
        imu_spec: IMUSpec = LN200S_SPEC,
        gps_spec: GPSSpec = TR2S_LEO_LV_SPEC,
        guidance_cfg: GuidanceConfig | None = None,
        control_gains: TVCControlGains | None = None,
        backend: RumocaINSBackend | None = None,
        dt_imu_s: float = 0.005,
        ctrl_rate_hz: float = 100.0,
        guid_rate_hz: float = 10.0,
        p0_cov: np.ndarray | None = None,
    ) -> None:
        if nav_filter not in ("mekf", "ukf"):
            raise ValueError(f"nav_filter must be 'mekf' or 'ukf', got {nav_filter!r}")
        self.nav_filter_name: NavFilterKind = nav_filter
        self.imu_spec = imu_spec
        self.gps_spec = gps_spec
        self.backend = RumocaINSBackend() if backend is None else backend

        if nav_filter == "mekf":
            self.nav: _BaseINSFilter = ErrorStateMEKF(
                self.backend, x0_imu, imu_spec, gps_spec, dt_nom_s=dt_imu_s, P0=p0_cov
            )
        else:
            self.nav = ManifoldUKF(
                self.backend, x0_imu, imu_spec, gps_spec, dt_nom_s=dt_imu_s, P0=p0_cov
            )

        self.guidance = AscentGuidance(guidance_cfg)
        self.control = TVCAttitudeController(control_gains)

        self.phase: GNCPhase = GNCPhase.S1_BURN
        self.t_bo1: float | None = None
        self.t_stage: float | None = None
        self.t_bo2: float | None = None
        self._m_hat = S1_M_FULL
        self._burnout_timer = 0.0

        self._ctrl_period = 1.0 / ctrl_rate_hz
        self._guid_period = 1.0 / guid_rate_hz
        self._last_ctrl_t = -1e9
        self._last_guid_t = -1e9
        self._u_t_cmd = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self._delta_cmd = np.zeros(2, dtype=np.float64)
        self._last_t: float | None = None

    @property
    def staged(self) -> bool:
        return self.phase in (GNCPhase.S2_BURN, GNCPhase.ORBIT)

    def _update_phase_and_mass(
        self,
        t_s: float,
        dt_s: float,
        imu: IMUReading,
        *,
        guid_due: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        f_x_corr = float(imu.f_meas_b[0] - self.nav.x[13])
        if self.phase == GNCPhase.S1_BURN:
            self._m_hat = max(S1_M_FULL - S1_MDOT_KG_S * t_s, 134000.0)
            if t_s > 5.0 and f_x_corr < G0_STD:
                self._burnout_timer += dt_s
                if self._burnout_timer >= 0.05:
                    self.t_bo1 = t_s
                    self._burnout_timer = 0.0
                    self.phase = GNCPhase.COAST
            else:
                self._burnout_timer = 0.0
            return None
        if self.phase == GNCPhase.COAST:
            assert self.t_bo1 is not None
            if not guid_due:
                return None
            cm = self.nav.cm_state(self._m_hat, staged=False, omega_meas_b=imu.omega_meas_b)
            if self.guidance.should_stage(t_s, self.t_bo1, cm[0], cm[1]):
                self.t_stage = t_s
                self._m_hat = S2_M_FULL
                self._burnout_timer = 0.0
                self.phase = GNCPhase.S2_BURN
                self._last_guid_t = -1e9
                self._last_ctrl_t = -1e9
                return None
            return cm
        if self.phase == GNCPhase.S2_BURN:
            assert self.t_stage is not None
            self._m_hat = max(S2_M_FULL - S2_MDOT_KG_S * (t_s - self.t_stage), S2_M_EMPTY)
            if (t_s - self.t_stage) > 5.0 and f_x_corr < G0_STD:
                self._burnout_timer += dt_s
                if self._burnout_timer >= 0.05:
                    self.t_bo2 = t_s
                    self._burnout_timer = 0.0
                    self.phase = GNCPhase.ORBIT
            else:
                self._burnout_timer = 0.0
            return None
        return None

    def step(
        self,
        t_s: float,
        imu: IMUReading,
        gps: GPSReading | None = None,
    ) -> TVCCommand:
        """Advance N (200 Hz / 5 Hz), G (10 Hz), and C (100 Hz) from sensor readings only."""
        dt_s = 0.0 if self._last_t is None else max(0.0, t_s - self._last_t)
        self._last_t = t_s

        # Navigation (N)
        if dt_s > 0.0:
            self.nav.predict(t_s - dt_s, dt_s, imu)
        if gps is not None and gps.valid:
            self.nav.update_gps(t_s, gps)

        # Phase / solid-burnout / staging logic (should_stage gated at guidance rate 10 Hz)
        guid_due = (t_s - self._last_guid_t) >= self._guid_period - 1e-9
        cm = self._update_phase_and_mass(t_s, dt_s, imu, guid_due=guid_due)
        staged = self.staged
        guid_due = (t_s - self._last_guid_t) >= self._guid_period - 1e-9
        ctrl_due = (t_s - self._last_ctrl_t) >= self._ctrl_period - 1e-9

        if guid_due or ctrl_due:
            if cm is None:
                cm = self.nav.cm_state(self._m_hat, staged=staged, omega_meas_b=imu.omega_meas_b)
            r_cm, v_cm, q_hat, omega_hat = cm

            # Guidance (G) at 10 Hz
            if guid_due:
                self._last_guid_t = t_s
                self._u_t_cmd = self.guidance.compute(t_s, self.phase, r_cm, v_cm, self._m_hat, self.t_stage)

            # Attitude Control (C) at 100 Hz
            if ctrl_due:
                self._last_ctrl_t = t_s
                if self.phase == GNCPhase.S1_BURN:
                    thrust_n = S1_THRUST_N
                elif self.phase == GNCPhase.S2_BURN:
                    thrust_n = S2_THRUST_N
                else:
                    thrust_n = 0.0
                self._delta_cmd = self.control.compute(
                    q_hat,
                    omega_hat,
                    self._u_t_cmd,
                    self._m_hat,
                    staged=staged,
                    thrust_n=thrust_n,
                    rate_null_only=self.guidance.rate_null_mode,
                )

        s1_cmd = 1.0 if self.phase == GNCPhase.S1_BURN else 0.0
        s2_cmd = 1.0 if self.phase == GNCPhase.S2_BURN else 0.0
        staged_cmd = 1.0 if staged else 0.0
        return TVCCommand(
            stage1_cmd=s1_cmd,
            stage2_cmd=s2_cmd,
            staged_cmd=staged_cmd,
            delta_cmd_rad=self._delta_cmd.copy(),
            phase=self.phase,
            u_thrust_eci=self._u_t_cmd.copy(),
            psi_gems_rad=self.guidance.psi_gems_rad,
        )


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
