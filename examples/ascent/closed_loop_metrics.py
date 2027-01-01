"""Telemetry buffering and orbit/navigation metric assembly for closed-loop ascent."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from common.quat import cross3, quat_norm, quat_to_dcm
from controller.gnc import GNCPhase, NavFilterKind, boxminus
from controller.gnc.specs import G0_STD, GPSSpec, IMUSpec, VehicleConfig, sensor_lever_arm_b
from examples.ascent.closed_loop_setup import PlantSlots
from examples.ascent.open_loop import orbital_elements_j2
from sim.py.ic_builder import J2_WGS84, MU_WGS84, RE_WGS84


class AscentLog:
    """Buffers decimated ascent telemetry snapshots and navigation error vectors."""

    def __init__(
        self,
        slots: PlantSlots,
        imu_pos_vrs_m: tuple[float, float, float],
        vehicle_cfg: VehicleConfig | None = None,
    ) -> None:
        self._slots = slots
        self._imu_pos_vrs_m = imu_pos_vrs_m
        self._vehicle_cfg = vehicle_cfg
        self.t: list[float] = []
        self.x: list[np.ndarray] = []
        self.phase: list[int] = []
        self.delta_cmd: list[np.ndarray] = []
        self.delta_act: list[np.ndarray] = []
        self.qbar: list[float] = []
        self.aoa: list[float] = []
        self.gems: list[float] = []
        self.nav_err: list[np.ndarray] = []
        self.nav_sig: list[np.ndarray] = []
        # Liquid / slosh / flex telemetry
        self.throttle_cmd: list[float] = []
        self.throttle_eff: list[float] = []
        self.ax_g: list[float] = []
        self.slosh_qy: list[tuple[float, float]] = []
        self.slosh_qz: list[tuple[float, float]] = []
        self.slosh_m: list[tuple[float, float]] = []
        self.slosh_f_hz: list[tuple[float, float]] = []
        self.flex_eta: list[np.ndarray] = []
        self.flex_w_nose: list[np.ndarray] = []
        self.flex_f_hz: list[tuple[float, float]] = []

    def _r_imu_b(self, mass_kg: float, staged: bool) -> np.ndarray:
        if self._vehicle_cfg is None:
            return sensor_lever_arm_b(self._imu_pos_vrs_m, mass_kg, staged)
        v = self._vehicle_cfg
        if staged:
            f = min(max((mass_kg - v.s2_m_empty) / (v.s2_m_full - v.s2_m_empty), 0.0), 1.0)
            xcg = v.s2_xcg_empty + (v.s2_xcg_full - v.s2_xcg_empty) * f
        else:
            f = min(max((mass_kg - v.s1_m_empty) / (v.s1_m_full - v.s1_m_empty), 0.0), 1.0)
            xcg = v.s1_xcg_empty + (v.s1_xcg_full - v.s1_xcg_empty) * f
        return np.array([xcg - float(self._imu_pos_vrs_m[0]), float(self._imu_pos_vrs_m[1]), float(self._imu_pos_vrs_m[2])], dtype=np.float64)

    def pack_14_state(self, x_full: np.ndarray) -> np.ndarray:
        out = np.empty(14, dtype=np.float64)
        out[0:13] = x_full[0:13]
        out[13] = x_full[self._slots.st_m]
        return out

    def record(
        self,
        t_snap: float,
        x_snap: np.ndarray,
        y_snap: np.ndarray,
        phase_snap: GNCPhase,
        staged_snap: bool,
        cmd_snap: Any,
        delta_snap: np.ndarray,
        qbar_snap: float,
        aoa_snap: float,
        nav_x: np.ndarray,
        nav_P: np.ndarray,
    ) -> None:
        sl = self._slots
        c_ib = quat_to_dcm(x_snap[6:10])
        r_imu_b = self._r_imu_b(float(x_snap[sl.st_m]), staged_snap)
        x_true_imu = np.concatenate(
            [
                x_snap[0:3] + c_ib @ r_imu_b,
                x_snap[3:6] + c_ib @ cross3(x_snap[10:13], r_imu_b),
                quat_norm(x_snap[6:10]),
                y_snap[sl.y_bg_tot : sl.y_bg_tot + 3],
                y_snap[sl.y_ba_tot : sl.y_ba_tot + 3],
            ]
        )
        self.t.append(t_snap)
        self.x.append(self.pack_14_state(x_snap))
        self.phase.append(int(phase_snap))
        self.delta_cmd.append(cmd_snap.delta_cmd_rad.copy())
        self.delta_act.append(delta_snap.copy())
        self.qbar.append(qbar_snap)
        self.aoa.append(aoa_snap)
        self.gems.append(math.degrees(cmd_snap.psi_gems_rad))
        self.nav_err.append(boxminus(nav_x, x_true_imu))
        self.nav_sig.append(np.sqrt(np.maximum(np.diag(nav_P), 0.0)))

        self.throttle_cmd.append(float(getattr(cmd_snap, "throttle_cmd", 1.0)))
        self.throttle_eff.append(float(y_snap[sl.y_thr_eff]) if sl.y_thr_eff >= 0 else 1.0)
        if sl.y_imu_f_true >= 0:
            self.ax_g.append(float(y_snap[sl.y_imu_f_true]) / G0_STD)
        elif sl.y_f_thrust_x >= 0:
            self.ax_g.append(float(y_snap[sl.y_f_thrust_x]) / (float(x_snap[sl.st_m]) * G0_STD))
        else:
            self.ax_g.append(0.0)
        if len(sl.st_slosh) == 8:
            self.slosh_qy.append((float(x_snap[sl.st_slosh[0]]), float(x_snap[sl.st_slosh[4]])))
            self.slosh_qz.append((float(x_snap[sl.st_slosh[2]]), float(x_snap[sl.st_slosh[6]])))
            self.slosh_m.append((float(y_snap[sl.y_slosh_m1]), float(y_snap[sl.y_slosh_m2])))
            inv_2pi = 1.0 / (2.0 * math.pi)
            self.slosh_f_hz.append((float(y_snap[sl.y_slosh_w1]) * inv_2pi, float(y_snap[sl.y_slosh_w2]) * inv_2pi))
        else:
            self.slosh_qy.append((0.0, 0.0))
            self.slosh_qz.append((0.0, 0.0))
            self.slosh_m.append((0.0, 0.0))
            self.slosh_f_hz.append((0.0, 0.0))
        if len(sl.st_flex) == 8:
            self.flex_eta.append(
                np.array(
                    [
                        x_snap[sl.st_flex[0]],
                        x_snap[sl.st_flex[2]],
                        x_snap[sl.st_flex[4]],
                        x_snap[sl.st_flex[6]],
                    ],
                    dtype=np.float64,
                )
            )
            self.flex_w_nose.append(y_snap[sl.y_flex_wnose : sl.y_flex_wnose + 2].copy())
            self.flex_f_hz.append((float(y_snap[sl.y_flex_f1]), float(y_snap[sl.y_flex_f2])))
        else:
            self.flex_eta.append(np.zeros(4, dtype=np.float64))
            self.flex_w_nose.append(np.zeros(2, dtype=np.float64))
            self.flex_f_hz.append((0.0, 0.0))


def assemble_closed_loop_result(
    *,
    nav_filter: NavFilterKind,
    imu_spec: IMUSpec,
    gps_spec: GPSSpec,
    target_alt_km: float,
    wind_e0_mps: float,
    wind_n0_mps: float,
    pad_tilt_deg: float,
    t_end: float,
    log: AscentLog,
    t_asc: np.ndarray,
    x_asc: np.ndarray,
    ph_asc: np.ndarray,
    t_orb_arr: np.ndarray,
    x_orb_arr: np.ndarray,
    burnout_state: np.ndarray | None,
    truth_t_bo1: float | None,
    truth_t_stage: float | None,
    truth_t_bo2: float | None,
    impacted: bool,
    t_impact: float | None,
    ascent_wall_s: float,
    orbit_solve_s: float,
    total_s: float,
    max_tvc_deg: float,
    max_qbar_kpa: float,
    max_aoa_deg: float,
    gems_peak_deg: float,
    sat_accel_count: int,
    sat_gyro_count: int,
    vehicle: str = "nesc",
    enable_throttle: bool = False,
    enable_slosh: bool = False,
    enable_flex: bool = False,
    notch_enabled: bool = False,
    max_ax_g: float = 0.0,
    prop_margin_kg: float = 0.0,
) -> dict[str, Any]:
    """Compute orbital conservation, navigation RMSE/3-sigma, and flat result payload."""
    nav_err = np.vstack(log.nav_err)
    nav_sig = np.vstack(log.nav_sig)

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

    pos_err_norm = np.linalg.norm(nav_err[:, 0:3], axis=1)
    vel_err_norm = np.linalg.norm(nav_err[:, 3:6], axis=1)
    att_err_deg = np.degrees(np.linalg.norm(nav_err[:, 6:9], axis=1))
    pos_in_3sig = np.all(np.abs(nav_err[:, 0:3]) <= 3.0 * nav_sig[:, 0:3], axis=1)
    vel_in_3sig = np.all(np.abs(nav_err[:, 3:6]) <= 3.0 * nav_sig[:, 3:6], axis=1)
    att_in_3sig = np.all(np.abs(nav_err[:, 6:9]) <= 3.0 * nav_sig[:, 6:9], axis=1)

    slosh_qy_arr = np.asarray(log.slosh_qy, dtype=np.float64)
    slosh_qz_arr = np.asarray(log.slosh_qz, dtype=np.float64)
    slosh_disp = np.hypot(slosh_qy_arr, slosh_qz_arr)
    flex_w_arr = np.vstack(log.flex_w_nose)
    flex_tip_mag = np.hypot(flex_w_arr[:, 0], flex_w_arr[:, 1])

    return {
        "vehicle": vehicle,
        "enable_throttle": enable_throttle,
        "enable_slosh": enable_slosh,
        "enable_flex": enable_flex,
        "notch_enabled": notch_enabled,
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
        "max_ax_g": max_ax_g,
        "prop_margin_kg": prop_margin_kg,
        "max_slosh_disp_m": float(np.max(slosh_disp)) if slosh_disp.size else 0.0,
        "max_flex_tip_m": float(np.max(flex_tip_mag)) if flex_tip_mag.size else 0.0,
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
        "delta_cmd_deg": np.degrees(np.vstack(log.delta_cmd)),
        "delta_act_deg": np.degrees(np.vstack(log.delta_act)),
        "qbar_kpa": np.asarray(log.qbar, dtype=np.float64),
        "aoa_deg": np.asarray(log.aoa, dtype=np.float64),
        "gems_deg": np.asarray(log.gems, dtype=np.float64),
        "nav_err": nav_err,
        "nav_sig": nav_sig,
        "throttle_cmd": np.asarray(log.throttle_cmd, dtype=np.float64),
        "throttle_eff": np.asarray(log.throttle_eff, dtype=np.float64),
        "ax_g": np.asarray(log.ax_g, dtype=np.float64),
        "slosh_qy": slosh_qy_arr,
        "slosh_qz": slosh_qz_arr,
        "slosh_m": np.asarray(log.slosh_m, dtype=np.float64),
        "slosh_f_hz": np.asarray(log.slosh_f_hz, dtype=np.float64),
        "flex_eta": np.vstack(log.flex_eta),
        "flex_w_nose": flex_w_arr,
        "flex_f_hz": np.asarray(log.flex_f_hz, dtype=np.float64),
    }
