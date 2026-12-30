"""Ascent guidance: gravity-turn Stage 1, apogee coast trigger, Stage 2 PEG + GEMS."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from controller.gnc.manifold import GNCPhase
from controller.gnc.specs import (
    G0_STD,
    S1_BURN_S,
    S2_BURN_S,
    S2_ISP_S,
    S2_M_FULL,
    S2_MDOT_KG_S,
)
from sim.py.ic_builder import MU_WGS84, OMEGA_E, RE_WGS84


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def _local_enu_basis(r_eci: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return orthonormal ``(u_r, u_e, u_n)`` radial-up, east, north unit vectors in ECI."""
    rx, ry, rz = float(r_eci[0]), float(r_eci[1]), float(r_eci[2])
    inv_r = 1.0 / math.sqrt(rx * rx + ry * ry + rz * rz)
    urx, ury, urz = rx * inv_r, ry * inv_r, rz * inv_r
    # east = z_hat x u_r = (-ury, urx, 0)
    em = math.hypot(ury, urx)
    if em < 1e-8:
        uex, uey, uez = 0.0, 1.0, 0.0
    else:
        inv_e = 1.0 / em
        uex, uey, uez = -ury * inv_e, urx * inv_e, 0.0
    # u_n = u_r x u_e
    unx = ury * uez - urz * uey
    uny = urz * uex - urx * uez
    unz = urx * uey - ury * uex
    return (
        np.array([urx, ury, urz], dtype=np.float64),
        np.array([uex, uey, uez], dtype=np.float64),
        np.array([unx, uny, unz], dtype=np.float64),
    )


def predict_kepler_apogee(r_eci: np.ndarray, v_eci: np.ndarray) -> tuple[float, float]:
    """Return ``(h_apo_m, time_to_apo_s)`` using exact two-body Keplerian relations."""
    rx, ry, rz = float(r_eci[0]), float(r_eci[1]), float(r_eci[2])
    vx, vy, vz = float(v_eci[0]), float(v_eci[1]), float(v_eci[2])
    rm = math.sqrt(rx * rx + ry * ry + rz * rz)
    vm2 = vx * vx + vy * vy + vz * vz
    eps = 0.5 * vm2 - MU_WGS84 / rm
    if eps >= -1e-6:
        return math.inf, math.inf
    a = -MU_WGS84 / (2.0 * eps)
    # h = r x v
    hx = ry * vz - rz * vy
    hy = rz * vx - rx * vz
    hz = rx * vy - ry * vx
    inv_mu = 1.0 / MU_WGS84
    inv_r = 1.0 / rm
    # e = (v x h) / mu - r / |r|
    ex = (vy * hz - vz * hy) * inv_mu - rx * inv_r
    ey = (vz * hx - vx * hz) * inv_mu - ry * inv_r
    ez = (vx * hy - vy * hx) * inv_mu - rz * inv_r
    ecc = math.sqrt(ex * ex + ey * ey + ez * ez)
    ra = a * (1.0 + ecc)
    h_apo = ra - RE_WGS84
    if ecc < 1e-8:
        return h_apo, 0.0
    rv = rx * vx + ry * vy + rz * vz
    # Eccentric anomaly E from (r, r.v)
    cos_e = _clamp((1.0 - rm / a) / ecc, -1.0, 1.0)
    sin_e = _clamp(rv / (ecc * math.sqrt(MU_WGS84 * a)), -1.0, 1.0)
    e_anom = math.atan2(sin_e, cos_e)
    mean_anom = e_anom - ecc * math.sin(e_anom)
    if mean_anom < 0.0:
        mean_anom += 2.0 * math.pi
    n_mean = math.sqrt(MU_WGS84 / (a * a * a))
    if mean_anom <= math.pi:
        t_to_apo = (math.pi - mean_anom) / n_mean
    else:
        t_to_apo = 0.0
    return h_apo, t_to_apo


def _s2_burn_integrals(mass_kg: float, t_go: float) -> tuple[float, float, float, float]:
    """Exact Tsiolkovsky thrust integrals ``(L, J, S, Q)`` for constant-thrust S2."""
    v_e = S2_ISP_S * G0_STD
    tau = max(mass_kg / S2_MDOT_KG_S, t_go + 1e-3)
    L = v_e * math.log(tau / (tau - t_go))
    J = L * tau - v_e * t_go
    S = -L * (tau - t_go) + v_e * t_go
    Q = S * tau - 0.5 * v_e * t_go * t_go
    return L, J, S, Q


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


class AscentGuidance:
    """Closed-loop ascent guidance targeting circular equatorial LEO via TVC only."""

    def __init__(self, cfg: GuidanceConfig | None = None) -> None:
        self.cfg = GuidanceConfig() if cfg is None else cfg
        self.r_target = RE_WGS84 + self.cfg.target_alt_m
        self.v_circ_target = math.sqrt(MU_WGS84 / self.r_target)
        # Nominal S2 centroid lead time J/L ≈ 39.7 s
        L0, J0, _, _ = _s2_burn_integrals(S2_M_FULL, S2_BURN_S)
        self.nominal_dt_pre_s = J0 / L0
        self._last_u_r = 0.0
        self._last_psi = 0.0
        self._gems_sign = 1.0
        self._s2_hold_u_eci: np.ndarray | None = None
        self.rate_null_mode = False
        self.psi_gems_rad = 0.0

    def _s1_pitch_rad(
        self,
        t_s: float,
        r_cm: np.ndarray,
        v_cm: np.ndarray,
        u_r: np.ndarray,
        u_e: np.ndarray,
    ) -> float:
        cfg = self.cfg
        if t_s <= cfg.vertical_rise_s:
            return 0.5 * math.pi

        # Earth-relative velocity pitch angle (zero-AoA gravity turn reference)
        # v_rel = v_cm - [0, 0, OMEGA_E] x r_cm = (vx + OMEGA_E*ry, vy - OMEGA_E*rx, vz)
        vrx = float(v_cm[0]) + OMEGA_E * float(r_cm[1])
        vry = float(v_cm[1]) - OMEGA_E * float(r_cm[0])
        vrz = float(v_cm[2])
        v_vert = vrx * float(u_r[0]) + vry * float(u_r[1]) + vrz * float(u_r[2])
        v_east = max(vrx * float(u_e[0]) + vry * float(u_e[1]) + vrz * float(u_e[2]), 1.0)
        fpa_rel = math.atan2(v_vert, v_east)

        # C1-continuous raised-cosine pitchover pulse below fpa_rel:
        # starts at 0 at vertical_rise_s, peaks at kick_bias_deg, returns smoothly to 0 at kick_end_s
        if t_s < cfg.kick_end_s:
            s = (t_s - cfg.vertical_rise_s) / max(cfg.kick_end_s - cfg.vertical_rise_s, 1e-6)
            pulse = 0.5 * (1.0 - math.cos(2.0 * math.pi * s))
            kick_offset = math.radians(cfg.kick_bias_deg) * pulse
            return _clamp(fpa_rel - kick_offset, math.radians(30.0), 0.5 * math.pi)

        # Gentle bounded trim on predicted coast apogee error (attenuated near high qbar)
        h_apo_pred, _ = predict_kepler_apogee(r_cm, v_cm)
        alt_m = math.sqrt(float(r_cm[0] * r_cm[0] + r_cm[1] * r_cm[1] + r_cm[2] * r_cm[2])) - RE_WGS84
        trim_weight = _clamp((alt_m - 12000.0) / 15000.0, 0.0, 1.0)
        if math.isfinite(h_apo_pred) and alt_m > 12000.0 and cfg.s1_apogee_trim_gain_deg_per_km > 0.0:
            err_km = (h_apo_pred - self.cfg.target_alt_m) / 1e3
            trim_deg = _clamp(
                -cfg.s1_apogee_trim_gain_deg_per_km * err_km,
                -cfg.s1_apogee_trim_max_deg,
                cfg.s1_apogee_trim_max_deg,
            )
            trim_rad = math.radians(trim_deg) * trim_weight
        else:
            trim_rad = 0.0
        return _clamp(fpa_rel + trim_rad, math.radians(30.0), 0.5 * math.pi)

    def should_stage(
        self,
        t_s: float,
        t_bo1: float,
        r_cm: np.ndarray,
        v_cm: np.ndarray,
    ) -> bool:
        coast_elapsed = t_s - t_bo1
        if coast_elapsed < 10.0:
            return False
        if self.cfg.coast_trigger_override_s is not None:
            return coast_elapsed >= self.cfg.coast_trigger_override_s
        h_apo, t_to_apo = predict_kepler_apogee(r_cm, v_cm)
        # Dynamic lead time around nominal S2 burn centroid (shifted slightly for high apogees)
        dt_pre = self.nominal_dt_pre_s
        if math.isfinite(h_apo) and h_apo < self.cfg.target_alt_m - 5000.0:
            dt_pre = min(self.nominal_dt_pre_s + 2.5, 45.0)
        if t_to_apo <= dt_pre:
            return True
        # Failsafe if vehicle is already descending past apogee
        rv = float(r_cm[0] * v_cm[0] + r_cm[1] * v_cm[1] + r_cm[2] * v_cm[2])
        return rv <= 0.0

    def compute(
        self,
        t_s: float,
        phase: GNCPhase,
        r_cm: np.ndarray,
        v_cm: np.ndarray,
        mass_kg: float,
        t_stage: float | None,
    ) -> np.ndarray:
        """Compute desired inertial thrust unit vector ``u_thrust_eci``."""
        u_r, u_e, u_n = _local_enu_basis(r_cm)
        self.rate_null_mode = False
        self.psi_gems_rad = 0.0

        if phase == GNCPhase.S1_BURN:
            if t_s >= S1_BURN_S - self.cfg.s1_hold_before_bo_s:
                self.rate_null_mode = True
            pitch = self._s1_pitch_rad(t_s, r_cm, v_cm, u_r, u_e)
            u_t = math.sin(pitch) * u_r + math.cos(pitch) * u_e
            return u_t / math.sqrt(float(u_t[0] * u_t[0] + u_t[1] * u_t[1] + u_t[2] * u_t[2]))

        if phase == GNCPhase.COAST or phase == GNCPhase.ORBIT:
            self._s2_hold_u_eci = None
            return u_e

        # Phase == S2_BURN: Closed-loop PEG + GEMS excess-dV yaw weave
        assert t_stage is not None
        t_elapsed = t_s - t_stage
        t_go = S2_BURN_S - t_elapsed
        if t_go <= self.cfg.peg_freeze_tgo_s:
            if self._s2_hold_u_eci is not None:
                self.psi_gems_rad = self._gems_sign * self._last_psi
                return self._s2_hold_u_eci
            t_go = max(t_go, 0.5)

        rm = math.sqrt(float(r_cm[0] * r_cm[0] + r_cm[1] * r_cm[1] + r_cm[2] * r_cm[2]))
        v_r = float(v_cm[0] * u_r[0] + v_cm[1] * u_r[1] + v_cm[2] * u_r[2])
        v_e = float(v_cm[0] * u_e[0] + v_cm[1] * u_e[1] + v_cm[2] * u_e[2])
        v_n = float(v_cm[0] * u_n[0] + v_cm[1] * u_n[1] + v_cm[2] * u_n[2])
        v_h = math.hypot(v_e, v_n)

        # Effective radial gravity + centrifugal acceleration averaged across burn
        a_eff_now = -MU_WGS84 / (rm * rm) + (v_h * v_h) / rm
        a_eff_tgt = -MU_WGS84 / (self.r_target * self.r_target) + (self.v_circ_target * self.v_circ_target) / self.r_target
        g_bar = 0.5 * (a_eff_now + a_eff_tgt)

        L, J, S, Q = _s2_burn_integrals(mass_kg, t_go)
        dv_r = 0.0 - v_r - g_bar * t_go
        dr = self.r_target - rm - v_r * t_go - 0.5 * g_bar * t_go * t_go

        det = L * Q - J * S
        if abs(det) > 1e-6:
            A = (dv_r * Q - dr * J) / det
            u_r_cmd = _clamp(A, -0.85, 0.85)
        else:
            u_r_cmd = self._last_u_r
        self._last_u_r = u_r_cmd

        # GEMS: bleed excess solid-motor dV via symmetric out-of-plane yaw weave
        horiz_scale = math.sqrt(max(1.0 - u_r_cmd * u_r_cmd, 0.05))
        dv_rem_horiz = L * horiz_scale
        dv_req = max(self.v_circ_target - v_e, 0.0)
        if dv_rem_horiz > dv_req + 1.0:
            cos_psi = _clamp(dv_req / dv_rem_horiz, math.cos(math.radians(self.cfg.max_gems_yaw_deg)), 1.0)
            psi_mag = math.acos(cos_psi)
        else:
            psi_mag = 0.0

        # Flip weave sign smoothly so cross-track velocity & inclination cancel to ~0 deg
        if psi_mag > 1e-4:
            if t_go < 0.65 * S2_BURN_S and self._gems_sign * v_n > 5.0:
                self._gems_sign = -self._gems_sign
        else:
            self._gems_sign = 1.0
        self._last_psi = psi_mag
        psi_cmd = self._gems_sign * psi_mag
        self.psi_gems_rad = psi_cmd

        u_h = math.cos(psi_cmd) * u_e + math.sin(psi_cmd) * u_n
        u_t = u_r_cmd * u_r + horiz_scale * u_h
        u_t /= math.sqrt(float(u_t[0] * u_t[0] + u_t[1] * u_t[1] + u_t[2] * u_t[2]))
        if t_go <= self.cfg.peg_freeze_tgo_s + 0.15:
            self._s2_hold_u_eci = u_t.copy()
        return u_t
