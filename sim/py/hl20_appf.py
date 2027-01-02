#!/usr/bin/env python3
"""NASA TM-107580 Appendix F dynamic check-case runner & scan-overlay plotter.

Runs ALL 12 Appendix F maneuvers (4 maneuvers × 3 trim cases) on the lean
13-state `unified_hl20` plant coupled with `libhl20_aero.so` and the TM-107580
Sec. 4.1 manual SAS control laws (PitchControl, RollControl, YawControl,
SpeedControl, and HL20Mixer with 7 rate-limited actuators):

  - Trim Case 0: 300 KEAS, 10,000 ft  -> Pitch (F-3..22), Roll (F-23..42), Yaw (F-43..62), SB (F-63..82)
  - Trim Case 2: Mach 2.0, 58,700 ft  -> Pitch (F-83..102), Roll (F-103..122), Yaw (F-123..142), SB (F-143..162)
  - Trim Case 4: Mach 4.0, 104,000 ft -> Pitch (F-163..182), Roll (F-183..202), Yaw (F-203..222), SB (F-223..242)

Note on Trim Case 4 altitude: Appendix F index (F-1) prints "105,000 feet",
while all plot headers (F-163..F-242) run at 104,000 ft (see docs/hl20_errata.md).
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rocket_params import FT2M, G0_STD
from sim.py.hl20_aero import HL20AeroModel, load_hl20_params
from sim.py.hl20_trim import make_hl20_plant_params
from sim.py.ic_builder import build_eci_ic
from sim.py.plant_wrapper import CPlant

OVERLAY_DIR = REPO_ROOT / "validation" / "reentry" / "ref_images" / "overlays"
PA2PSF = (FT2M * FT2M) / 4.4482216152605


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def tm107580_fcs_step(
    *,
    dc_pilot: float,
    dw_pilot: float = 0.0,
    dp_pilot: float = 0.0,
    dlsb_com: float = 0.0,
    alpha_deg: float = 0.0,
    beta_deg: float = 0.0,
    p_deg_s: float = 0.0,
    q_deg_s: float,
    r_deg_s: float,
    nz_g: float,
    phi_rad: float,
    theta_rad: float,
    qbar_psf: float,
    mach: float,
    v_fps: float,
    x_ctrl: np.ndarray,
    dt: float,
    duf_offset: float = 0.0,
    clamp_decmd_for_mixer: bool = False,
) -> tuple[np.ndarray, float, float, float, float, np.ndarray]:
    """Full 4-axis TM-107580 Sec. 4.1 + Appendix B-11 FCS & HL20Mixer step.

    Controller state ``x_ctrl`` (11 states):
      ``[qdegf, gamdotf, detrim, rbw_f, dle, dre, dul, dur, dll, dlr, dr]``

    Accepts legacy 10-state ``x_ctrl`` (without ``rbw_f``) transparently.
    Returns ``(ctrl_8_deg, decmd_deg, dacmd_deg, drcmd_deg, dsbcmd_deg, x_ctrl_next)``
    where ``ctrl_8_deg`` = ``[DBFUL, DBFUR, DBFLL, DBFLR, DWFL, DWFR, DRUD, DLG]``.
    """
    if len(x_ctrl) == 10:
        qdegf, gamdotf, detrim, dle, dre, dul, dur, dll, dlr, dr = [float(v) for v in x_ctrl]
        rbw_f = 0.0
    else:
        qdegf, gamdotf, detrim, rbw_f, dle, dre, dul, dur, dll, dlr, dr = [float(v) for v in x_ctrl]

    # --- PitchControl (NZQ + auto-trim) ---
    rsqlaw, colmax = 0.6, 7.5
    gdqdc, gdegcm, gqbar1 = 5.0, -3.0, 179.0
    fqba, fqbb, fqbt = 1.0, 1.0, 0.50
    fnza, fnzb, fnzt = 0.10, 1.0, 0.30
    fatt = 0.45

    colshc = (1.0 - rsqlaw) * dc_pilot + (rsqlaw / colmax) * dc_pilot * abs(dc_pilot)
    gqbar = _clip(gqbar1 / (qbar_psf + 0.1), 0.2, 2.0)
    gmach = _clip(5.0 * mach - 4.0, 1.0, 6.0)
    gq = gqbar * gmach

    tanphi_l = _clip(math.sin(phi_rad) / (math.cos(phi_rad) + 1e-6), -1.0, 1.0)
    qcoord = q_deg_s - r_deg_s * tanphi_l
    qfil = (fqba / fqbt) * qcoord + (fqbb - fqba / fqbt) * qdegf
    deq = gq * (qfil - gdqdc * colshc)

    coordnz = _clip(math.cos(theta_rad) / (math.cos(phi_rad) + 1e-6), 0.90, 1.41)
    gamdot = 1843.0 * (nz_g - coordnz) / (v_fps + 0.1)
    gfil = (fnza / fnzt) * gamdot + (fnzb - fnza / fnzt) * gamdotf
    degc = -gdegcm * (gq * gfil)

    # Raw decmd can exceed ±30° so upper/lower body flaps assist (verified vs F-140, F-160, F-240)
    decmd_raw = deq + degc + detrim
    decmd_for_mix = _clip(decmd_raw, -30.0, 30.0) if clamp_decmd_for_mixer else decmd_raw

    # --- RollControl (roll-rate damper + stick gain) ---
    gdadwl, gdadwr, gdap = 0.67, 0.67, -1.4
    da_stick = (gdadwr if dw_pilot >= 0.0 else gdadwl) * dw_pilot
    dacmd = _clip(da_stick + gdap * p_deg_s, -30.0, 30.0)

    # --- YawControl (yaw washout damper + Mach-scheduled ARI) ---
    gdrdp, gdrda, grsas, tau_wash = -11.1, -0.01, 40.0, 2.0
    ari_gain = gdrda if mach >= 0.9 else 0.0
    dr_wash = (grsas * 0.01745) * (r_deg_s - rbw_f)
    drcmd = _clip(gdrdp * dp_pilot + ari_gain * dacmd + dr_wash, -30.0, 30.0)

    # --- SpeedControl ---
    dsbcmd = 0.0375 * dlsb_com * dlsb_com

    # --- HL20Mixer (NASA TM-107580 Appendix B, p. B-11) ---
    sb_auth = max(0.0, 60.0 - abs(dacmd))
    dsb_l = _clip(dsbcmd, 0.0, sb_auth)
    sb_y = (-dsb_l + 10.0) if dsb_l > 15.0 else (-0.333 * dsb_l)

    duf_y = (decmd_for_mix + 15.0) if decmd_for_mix < -15.0 else 0.0
    dlf_y = (decmd_for_mix - 15.0) if decmd_for_mix > 15.0 else 0.0

    # Mach-scheduled roll flap gains from CSMixer (B-11)
    f1_m = _clip(1.0 + (mach - 1.0), 1.0, 4.0)            # 1 for M<=1, ramps to 4 at M=4
    f2_m = _clip(1.0 - 2.0 * (mach - 1.0), -1.0, 1.0)     # +1 for M<=1, ramps to -1 at M=2
    da_u = f1_m * dacmd
    da_l = f2_m * dacmd

    # Supersonic sideslip/bedot yaw-roll damper via lower body flaps (M > 1.2, B-11)
    if mach > 1.2:
        a_rad = math.radians(alpha_deg)
        bedot = p_deg_s * math.sin(a_rad) - r_deg_s * math.cos(a_rad)
        db_beta = -10.0 * beta_deg - 40.0 * bedot
    else:
        db_beta = 0.0

    dul_ail = _clip(da_u, -100.0, 0.0)
    dur_ail = _clip(-da_u, -100.0, 0.0)
    dll_ail = _clip(da_l, 0.0, 100.0)
    dlr_ail = _clip(-da_l, 0.0, 100.0)

    cmd_7 = np.array(
        [
            _clip(decmd_raw, -30.0, 30.0),
            _clip(decmd_raw, -30.0, 30.0),
            _clip(dul_ail + sb_y + duf_y + duf_offset, -60.0, 0.0),
            _clip(dur_ail + sb_y + duf_y + duf_offset, -60.0, 0.0),
            _clip(dll_ail + dsb_l + dlf_y + db_beta, 0.0, 60.0),
            _clip(dlr_ail + dsb_l + dlf_y - db_beta, 0.0, 60.0),
            drcmd,
        ],
        dtype=np.float64,
    )

    # Advance 4 controller filter states + 7 rate-limited first-order actuators (T=0.05s, ±20 deg/s)
    qdegf_n = qdegf + ((qcoord - qdegf) / fqbt) * dt
    gamdotf_n = gamdotf + ((gamdot - gamdotf) / fnzt) * dt
    detrim_n = detrim + ((dle - detrim) / fatt) * dt
    rbw_f_n = rbw_f + ((r_deg_s - rbw_f) / tau_wash) * dt

    act = np.array([dle, dre, dul, dur, dll, dlr, dr], dtype=np.float64)
    lo = (-30.0, -30.0, -60.0, -60.0, 0.0, 0.0, -30.0)
    hi = (30.0, 30.0, 0.0, 0.0, 60.0, 60.0, 30.0)
    for i in range(7):
        rate = _clip((cmd_7[i] - act[i]) / 0.05, -20.0, 20.0)
        act[i] = _clip(act[i] + rate * dt, lo[i], hi[i])

    x_ctrl_n = np.array([qdegf_n, gamdotf_n, detrim_n, rbw_f_n, *act], dtype=np.float64)
    ctrl_8 = np.array([act[2], act[3], act[4], act[5], act[0], act[1], act[6], 0.0], dtype=np.float64)
    return ctrl_8, float(decmd_raw), float(dacmd), float(drcmd), float(dsbcmd), x_ctrl_n


@dataclass(frozen=True)
class AppFCaseSpec:
    key: str            # e.g. "trim0_pitch"
    trim_key: str       # "trim0" | "trim2" | "trim4"
    maneuver: str       # "pitch" | "roll" | "yaw" | "sb"
    title: str
    t_end: float
    pulse_start: float
    pulse_end: float
    dc_pulse: float
    dw_pulse: float
    dp_pulse: float
    dlsb_base: float
    dlsb_pulse: float
    dlsb_after: float
    overlay_files: tuple[tuple[str, str, str], ...]  # (channel_key, overlay_png, panel_title)
    plot_name: str


APPF_CASES: tuple[AppFCaseSpec, ...] = (
    # --- Trim Case 0: 300 KEAS, 10,000 ft ---
    AppFCaseSpec(
        key="trim0_pitch", trim_key="trim0", maneuver="pitch",
        title="Trim 0 (300 KEAS, 10k ft) — AFT Pitch Stick Pulse",
        t_end=10.0, pulse_start=1.0, pulse_end=2.0,
        dc_pulse=1.0, dw_pulse=0.0, dp_pulse=0.0,
        dlsb_base=20.925, dlsb_pulse=20.925, dlsb_after=20.925,
        overlay_files=(
            ("alpha_deg", "t0_pitch_alpha.png", "α [deg] vs F-5 (ALPDEG)"),
            ("q_deg_s", "t0_pitch_q.png", "q [deg/s] vs F-9 (QDEG)"),
            ("de_cmd_deg", "t0_pitch_decmd.png", "δ_e,cmd [deg] vs F-20 (DECMD)"),
            ("dle_deg", "t0_pitch_dle.png", "δ_wf,L [deg] vs F-21 (DLE)"),
        ),
        plot_name="hl20_appf_overlay_trim0_pitch.png",
    ),
    AppFCaseSpec(
        key="trim0_roll", trim_key="trim0", maneuver="roll",
        title="Trim 0 (300 KEAS, 10k ft) — Right Roll Stick Pulse",
        t_end=10.0, pulse_start=1.0, pulse_end=2.0,
        dc_pulse=0.0, dw_pulse=20.0, dp_pulse=0.0,
        dlsb_base=20.925, dlsb_pulse=20.925, dlsb_after=20.925,
        overlay_files=(
            ("beta_deg", "t0_roll_beta.png", "β [deg] vs F-25 (BETADEG)"),
            ("p_deg_s", "t0_roll_p.png", "p [deg/s] vs F-29 (PDEG)"),
            ("r_deg_s", "t0_roll_r.png", "r [deg/s] vs F-29 (RDEG)"),
            ("da_cmd_deg", "t0_roll_dacmd.png", "δ_a,cmd [deg] vs F-40 (DACMD)"),
        ),
        plot_name="hl20_appf_overlay_trim0_roll.png",
    ),
    AppFCaseSpec(
        key="trim0_yaw", trim_key="trim0", maneuver="yaw",
        title="Trim 0 (300 KEAS, 10k ft) — Right Rudder Pedal Pulse",
        t_end=10.0, pulse_start=1.0, pulse_end=2.0,
        dc_pulse=0.0, dw_pulse=0.0, dp_pulse=0.5,
        dlsb_base=20.925, dlsb_pulse=20.925, dlsb_after=20.925,
        overlay_files=(
            ("beta_deg", "t0_yaw_beta.png", "β [deg] vs F-45 (BETADEG)"),
            ("p_deg_s", "t0_yaw_p.png", "p [deg/s] vs F-49 (PDEG)"),
            ("r_deg_s", "t0_yaw_r.png", "r [deg/s] vs F-49 (RDEG)"),
            ("dr_cmd_deg", "t0_yaw_drcmd.png", "δ_r,cmd [deg] vs F-60 (DRCMD)"),
        ),
        plot_name="hl20_appf_overlay_trim0_yaw.png",
    ),
    AppFCaseSpec(
        key="trim0_sb", trim_key="trim0", maneuver="sb",
        title="Trim 0 (300 KEAS, 10k ft) — Speedbrake Handle Pulse",
        t_end=20.0, pulse_start=1.0, pulse_end=4.0,
        dc_pulse=0.0, dw_pulse=0.0, dp_pulse=0.0,
        dlsb_base=20.925, dlsb_pulse=40.0, dlsb_after=0.0,
        overlay_files=(
            ("alpha_deg", "t0_sb_alpha.png", "α [deg] vs F-65 (ALPDEG)"),
            ("q_deg_s", "t0_sb_q.png", "q [deg/s] vs F-69 (QDEG)"),
            ("de_cmd_deg", "t0_sb_decmd.png", "δ_e,cmd [deg] vs F-80 (DECMD)"),
            ("dll_deg", "t0_sb_dll.png", "δ_bfl,L [deg] vs F-82 (DLL)"),
        ),
        plot_name="hl20_appf_overlay_trim0_sb.png",
    ),
    # --- Trim Case 2: Mach 2.0, 58,700 ft ---
    AppFCaseSpec(
        key="trim2_pitch", trim_key="trim2", maneuver="pitch",
        title="Trim 2 (Mach 2.0, 58.7k ft) — FWD Pitch Stick Pulse",
        t_end=10.0, pulse_start=1.0, pulse_end=2.0,
        dc_pulse=-1.0, dw_pulse=0.0, dp_pulse=0.0,
        dlsb_base=0.0, dlsb_pulse=0.0, dlsb_after=0.0,
        overlay_files=(
            ("alpha_deg", "t2_pitch_alpha.png", "α [deg] vs F-85 (ALPDEG)"),
            ("q_deg_s", "t2_pitch_q.png", "q [deg/s] vs F-89 (QDEG)"),
            ("de_cmd_deg", "t2_pitch_decmd.png", "δ_e,cmd [deg] vs F-100 (DECMD)"),
            ("dle_deg", "t2_pitch_dle.png", "δ_wf,L [deg] vs F-101 (DLE)"),
        ),
        plot_name="hl20_appf_overlay_trim2_pitch.png",
    ),
    AppFCaseSpec(
        key="trim2_roll", trim_key="trim2", maneuver="roll",
        title="Trim 2 (Mach 2.0, 58.7k ft) — Right Roll Stick Pulse",
        t_end=10.0, pulse_start=1.0, pulse_end=2.0,
        dc_pulse=0.0, dw_pulse=20.0, dp_pulse=0.0,
        dlsb_base=0.0, dlsb_pulse=0.0, dlsb_after=0.0,
        overlay_files=(
            ("beta_deg", "t2_roll_beta.png", "β [deg] vs F-105 (BETADEG)"),
            ("p_deg_s", "t2_roll_p.png", "p [deg/s] vs F-109 (PDEG)"),
            ("r_deg_s", "t2_roll_r.png", "r [deg/s] vs F-109 (RDEG)"),
            ("da_cmd_deg", "t2_roll_dacmd.png", "δ_a,cmd [deg] vs F-120 (DACMD)"),
        ),
        plot_name="hl20_appf_overlay_trim2_roll.png",
    ),
    AppFCaseSpec(
        key="trim2_yaw", trim_key="trim2", maneuver="yaw",
        title="Trim 2 (Mach 2.0, 58.7k ft) — Right Rudder Pedal Pulse",
        t_end=10.0, pulse_start=1.0, pulse_end=2.0,
        dc_pulse=0.0, dw_pulse=0.0, dp_pulse=0.5,
        dlsb_base=0.0, dlsb_pulse=0.0, dlsb_after=0.0,
        overlay_files=(
            ("beta_deg", "t2_yaw_beta.png", "β [deg] vs F-125 (BETADEG)"),
            ("p_deg_s", "t2_yaw_p.png", "p [deg/s] vs F-129 (PDEG)"),
            ("r_deg_s", "t2_yaw_r.png", "r [deg/s] vs F-129 (RDEG)"),
            ("dr_cmd_deg", "t2_yaw_drcmd.png", "δ_r,cmd [deg] vs F-140 (DRCMD)"),
        ),
        plot_name="hl20_appf_overlay_trim2_yaw.png",
    ),
    AppFCaseSpec(
        key="trim2_sb", trim_key="trim2", maneuver="sb",
        title="Trim 2 (Mach 2.0, 58.7k ft) — Speedbrake Handle Pulse",
        t_end=20.0, pulse_start=1.0, pulse_end=4.0,
        dc_pulse=0.0, dw_pulse=0.0, dp_pulse=0.0,
        dlsb_base=0.0, dlsb_pulse=40.0, dlsb_after=0.0,
        overlay_files=(
            ("alpha_deg", "t2_sb_alpha.png", "α [deg] vs F-145 (ALPDEG)"),
            ("q_deg_s", "t2_sb_q.png", "q [deg/s] vs F-149 (QDEG)"),
            ("de_cmd_deg", "t2_sb_decmd.png", "δ_e,cmd [deg] vs F-160 (DECMD)"),
            ("dll_deg", "t2_sb_dll.png", "δ_bfl,L [deg] vs F-162 (DLL)"),
        ),
        plot_name="hl20_appf_overlay_trim2_sb.png",
    ),
    # --- Trim Case 4: Mach 4.0, 104,000 ft ---
    AppFCaseSpec(
        key="trim4_pitch", trim_key="trim4", maneuver="pitch",
        title="Trim 4 (Mach 4.0, 104k ft) — AFT Pitch Stick Pulse",
        t_end=10.0, pulse_start=1.0, pulse_end=2.0,
        dc_pulse=1.0, dw_pulse=0.0, dp_pulse=0.0,
        dlsb_base=0.0, dlsb_pulse=0.0, dlsb_after=0.0,
        overlay_files=(
            ("alpha_deg", "t4_pitch_alpha.png", "α [deg] vs F-165 (ALPDEG)"),
            ("q_deg_s", "t4_pitch_q.png", "q [deg/s] vs F-169 (QDEG)"),
            ("de_cmd_deg", "t4_pitch_decmd.png", "δ_e,cmd [deg] vs F-180 (DECMD)"),
            ("dle_deg", "t4_pitch_dle.png", "δ_wf,L [deg] vs F-181 (DLE)"),
        ),
        plot_name="hl20_appf_overlay_trim4_pitch.png",
    ),
    AppFCaseSpec(
        key="trim4_roll", trim_key="trim4", maneuver="roll",
        title="Trim 4 (Mach 4.0, 104k ft) — Right Roll Stick Pulse",
        t_end=10.0, pulse_start=1.0, pulse_end=2.0,
        dc_pulse=0.0, dw_pulse=20.0, dp_pulse=0.0,
        dlsb_base=0.0, dlsb_pulse=0.0, dlsb_after=0.0,
        overlay_files=(
            ("beta_deg", "t4_roll_beta.png", "β [deg] vs F-185 (BETADEG)"),
            ("p_deg_s", "t4_roll_p.png", "p [deg/s] vs F-189 (PDEG)"),
            ("r_deg_s", "t4_roll_r.png", "r [deg/s] vs F-189 (RDEG)"),
            ("da_cmd_deg", "t4_roll_dacmd.png", "δ_a,cmd [deg] vs F-200 (DACMD)"),
        ),
        plot_name="hl20_appf_overlay_trim4_roll.png",
    ),
    AppFCaseSpec(
        key="trim4_yaw", trim_key="trim4", maneuver="yaw",
        title="Trim 4 (Mach 4.0, 104k ft) — Right Rudder Pedal Pulse",
        t_end=10.0, pulse_start=1.0, pulse_end=2.0,
        dc_pulse=0.0, dw_pulse=0.0, dp_pulse=0.5,
        dlsb_base=0.0, dlsb_pulse=0.0, dlsb_after=0.0,
        overlay_files=(
            ("alpha_deg", "t4_yaw_alpha.png", "α [deg] vs F-205 (ALPDEG)"),
            ("q_deg_s", "t4_yaw_q.png", "q [deg/s] vs F-209 (QDEG)"),
            ("de_cmd_deg", "t4_yaw_decmd.png", "δ_e,cmd [deg] vs F-220 (DECMD)"),
            ("dr_cmd_deg", "t4_yaw_drcmd.png", "δ_r,cmd [deg] vs F-220 (DRCMD)"),
        ),
        plot_name="hl20_appf_overlay_trim4_yaw.png",
    ),
    AppFCaseSpec(
        key="trim4_sb", trim_key="trim4", maneuver="sb",
        title="Trim 4 (Mach 4.0, 104k ft) — Speedbrake Handle Pulse",
        t_end=20.0, pulse_start=1.0, pulse_end=4.0,
        dc_pulse=0.0, dw_pulse=0.0, dp_pulse=0.0,
        dlsb_base=0.0, dlsb_pulse=40.0, dlsb_after=0.0,
        overlay_files=(
            ("alpha_deg", "t4_sb_alpha.png", "α [deg] vs F-225 (ALPDEG)"),
            ("q_deg_s", "t4_sb_q.png", "q [deg/s] vs F-229 (QDEG)"),
            ("de_cmd_deg", "t4_sb_decmd.png", "δ_e,cmd [deg] vs F-240 (DECMD)"),
            ("dll_deg", "t4_sb_dll.png", "δ_bfl,L [deg] vs F-242 (DLL)"),
        ),
        plot_name="hl20_appf_overlay_trim4_sb.png",
    ),
)


def _solve_fixed_flight_trim(
    plant: CPlant,
    aero: HL20AeroModel,
    vp: Any,
    *,
    mach: float,
    alt_ft: float,
    alpha_deg: float,
    gamma_deg: float,
    dbfu_deg: float,
    dbfl_deg: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Solve 1-D elevon trim (q̇ = 0) at exact NASA Appendix F (M, alt, α, γ, δ_bfu, δ_bfl)."""
    p_vec = make_hl20_plant_params(plant, vp, earth_omega=0.0)
    p_ptr = plant.dptr(p_vec)
    slot_cl = plant.p_slot("CL_hl20_in")
    y_a, y_m, y_v, y_h = plant.y_slot("alpha_deg"), plant.y_slot("mach"), plant.y_slot("tas_m_s"), plant.y_slot("alt_m")
    dx_buf = np.zeros(plant.n_state, dtype=np.float64)
    dx_ptr = plant.dptr(dx_buf)

    r_ref, v_ref, q_ref, w_ref = build_eci_ic(0.0, 0.0, alt_ft, (300.0 / FT2M, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), rotating_earth=False)
    y0 = plant.refresh_ptr(0.0, np.concatenate([r_ref, v_ref, q_ref, w_ref]), p_ptr)
    a_sound = float(y0[y_v]) / max(float(y0[y_m]), 1e-9)
    vt = mach * a_sound
    vn = vt * math.cos(math.radians(gamma_deg)) / FT2M
    vd = -vt * math.sin(math.radians(gamma_deg)) / FT2M
    r0, v0, q0, w0 = build_eci_ic(0.0, 0.0, alt_ft, (vn, 0.0, vd), (0.0, alpha_deg + gamma_deg, 0.0), (0.0, 0.0, 0.0), rotating_earth=False)
    x0 = np.concatenate([r0, v0, q0, w0])

    def qdot(de: float) -> float:
        y = plant.refresh_ptr(0.0, x0, p_ptr)
        c8 = np.array([dbfu_deg, dbfu_deg, dbfl_deg, dbfl_deg, de, de, 0.0, 0.0], dtype=np.float64)
        p_vec[slot_cl : slot_cl + 6] = aero.eval_si(
            alpha_deg=float(y[y_a]),
            beta_deg=0.0,
            mach=float(y[y_m]),
            omega_b_rad_s=np.zeros(3),
            tas_m_s=float(y[y_v]),
            alt_m=float(y[y_h]),
            controls_deg=c8,
        )
        plant.rhs_into_ptr(0.0, x0, p_ptr, dx_ptr)
        return float(dx_buf[11])

    lo, hi = -30.0, 30.0
    f_lo = qdot(lo)
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        f_mid = qdot(mid)
        if abs(f_mid) < 1e-13:
            return x0, mid
        if (f_lo > 0.0) == (f_mid > 0.0):
            lo, f_lo = mid, f_mid
        else:
            hi = mid
    return x0, 0.5 * (lo + hi)


def _initial_state_and_ctrl(
    trim_key: str,
    plant: CPlant,
    aero: HL20AeroModel,
    vp: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    if trim_key == "trim0":
        theta0_deg = math.degrees(2.0 * math.atan2(-0.09932, 0.9950556))
        r0, v0, q0, w0 = build_eci_ic(
            0.0, 0.0, 3048.0 / FT2M,
            (170.678 / FT2M, 0.0, 52.18176 / FT2M),
            (0.0, theta0_deg, 0.0),
            (0.0, 0.0, 0.0),
            rotating_earth=False,
        )
        x0 = np.concatenate([r0, v0, q0, w0])
        x_ctrl = np.array([0.0, 0.0, 5.5, 0.0, 5.5, 5.5, -6.42, -6.42, 16.42, 16.42, 0.0], dtype=np.float64)
        ctrl_8 = np.array([-6.42, -6.42, 16.42, 16.42, 5.5, 5.5, 0.0, 0.0], dtype=np.float64)
        return x0, x_ctrl, ctrl_8, 0.0

    if trim_key == "trim2":
        dbfu = -37.2
        x0, de = _solve_fixed_flight_trim(
            plant, aero, vp, mach=2.0, alt_ft=58700.0, alpha_deg=6.0, gamma_deg=-14.0, dbfu_deg=dbfu
        )
        duf_y0 = (de + 15.0) if de < -15.0 else 0.0
        duf_offset = dbfu - duf_y0
    else:
        dbfu = 0.0
        x0, de = _solve_fixed_flight_trim(
            plant, aero, vp, mach=4.0, alt_ft=104000.0, alpha_deg=17.0, gamma_deg=-3.0, dbfu_deg=dbfu
        )
        duf_offset = 0.0

    x_ctrl = np.array([0.0, 0.0, de, 0.0, de, de, dbfu, dbfu, 0.0, 0.0, 0.0], dtype=np.float64)
    ctrl_8 = np.array([dbfu, dbfu, 0.0, 0.0, de, de, 0.0, 0.0], dtype=np.float64)
    return x0, x_ctrl, ctrl_8, duf_offset


def simulate_appf_case(
    spec: AppFCaseSpec,
    plant: CPlant | None = None,
    aero: HL20AeroModel | None = None,
    vp: Any | None = None,
    *,
    dt: float = 0.005,
    t_end: float | None = None,
) -> dict[str, Any]:
    vp_u = vp or load_hl20_params()
    aero_u = aero or HL20AeroModel()
    plant_u = plant or CPlant.from_build("unified_hl20")
    p_vec = make_hl20_plant_params(plant_u, vp_u, earth_omega=0.0)
    p_ptr = plant_u.dptr(p_vec)

    slot_cl = plant_u.p_slot("CL_hl20_in")
    y_alpha = plant_u.y_slot("alpha_deg")
    y_beta = plant_u.y_slot("beta_deg")
    y_mach = plant_u.y_slot("mach")
    y_tas = plant_u.y_slot("tas_m_s")
    y_alt = plant_u.y_slot("alt_m")
    y_qbar = plant_u.y_slot("qbar_Pa")
    y_rpy = plant_u.y_slot("euler_rpy_deg")
    y_faero = plant_u.y_slot("F_aero_b")

    t_final = float(spec.t_end if t_end is None else t_end)
    x, x_ctrl, ctrl_8, duf_offset = _initial_state_and_ctrl(spec.trim_key, plant_u, aero_u, vp_u)
    dx_buf = np.zeros(plant_u.n_state, dtype=np.float64)
    dx_ptr = plant_u.dptr(dx_buf)
    mass_kg = float(vp_u.mass_kg)

    def eval_plant_rhs(t_s: float, x_s: np.ndarray, c8: np.ndarray) -> np.ndarray:
        y = plant_u.refresh_ptr(t_s, x_s, p_ptr)
        p_vec[slot_cl : slot_cl + 6] = aero_u.eval_si(
            alpha_deg=float(y[y_alpha]),
            beta_deg=float(y[y_beta]),
            mach=float(y[y_mach]),
            omega_b_rad_s=x_s[10:13],
            tas_m_s=float(y[y_tas]),
            alt_m=float(y[y_alt]),
            controls_deg=c8,
        )
        plant_u.rhs_into_ptr(t_s, x_s, p_ptr, dx_ptr)
        return dx_buf.copy()

    def pilot_inputs(t_s: float) -> tuple[float, float, float, float]:
        if spec.pulse_start <= t_s < spec.pulse_end:
            return spec.dc_pulse, spec.dw_pulse, spec.dp_pulse, spec.dlsb_pulse
        if t_s < spec.pulse_start:
            return 0.0, 0.0, 0.0, spec.dlsb_base
        return 0.0, 0.0, 0.0, spec.dlsb_after

    n_steps = int(round(t_final / dt))
    ts = np.zeros(n_steps + 1, dtype=np.float64)
    buf: dict[str, np.ndarray] = {
        k: np.zeros(n_steps + 1, dtype=np.float64)
        for k in (
            "alpha_deg", "beta_deg", "p_deg_s", "q_deg_s", "r_deg_s",
            "de_cmd_deg", "da_cmd_deg", "dr_cmd_deg", "dsb_cmd_deg",
            "dle_deg", "dul_deg", "dll_deg", "dr_deg", "nz_g", "mach", "alt_m",
        )
    }

    t0_wall = time.perf_counter()
    for k in range(n_steps + 1):
        t = k * dt
        ts[k] = t
        y = plant_u.refresh_ptr(t, x, p_ptr)
        p_vec[slot_cl : slot_cl + 6] = aero_u.eval_si(
            alpha_deg=float(y[y_alpha]),
            beta_deg=float(y[y_beta]),
            mach=float(y[y_mach]),
            omega_b_rad_s=x[10:13],
            tas_m_s=float(y[y_tas]),
            alt_m=float(y[y_alt]),
            controls_deg=ctrl_8,
        )
        y = plant_u.refresh_ptr(t, x, p_ptr)
        nz_g = -float(y[y_faero + 2]) / (mass_kg * G0_STD)
        dc_p, dw_p, dp_p, dlsb_p = pilot_inputs(t)
        phi_rad = math.radians(float(y[y_rpy]))
        theta_rad = math.radians(float(y[y_rpy + 1]))
        p_d, q_d, r_d = math.degrees(float(x[10])), math.degrees(float(x[11])), math.degrees(float(x[12]))

        _, decmd, dacmd, drcmd, dsbcmd, _ = tm107580_fcs_step(
            dc_pilot=dc_p, dw_pilot=dw_p, dp_pilot=dp_p, dlsb_com=dlsb_p,
            alpha_deg=float(y[y_alpha]), beta_deg=float(y[y_beta]),
            p_deg_s=p_d, q_deg_s=q_d, r_deg_s=r_d, nz_g=nz_g,
            phi_rad=phi_rad, theta_rad=theta_rad,
            qbar_psf=float(y[y_qbar]) * PA2PSF,
            mach=float(y[y_mach]), v_fps=float(y[y_tas]) / FT2M,
            x_ctrl=x_ctrl, dt=0.0, duf_offset=duf_offset,
        )
        buf["alpha_deg"][k] = float(y[y_alpha])
        buf["beta_deg"][k] = float(y[y_beta])
        buf["p_deg_s"][k] = p_d
        buf["q_deg_s"][k] = q_d
        buf["r_deg_s"][k] = r_d
        buf["de_cmd_deg"][k] = decmd
        buf["da_cmd_deg"][k] = dacmd
        buf["dr_cmd_deg"][k] = drcmd
        buf["dsb_cmd_deg"][k] = dsbcmd
        buf["dle_deg"][k] = float(x_ctrl[4])
        buf["dul_deg"][k] = float(x_ctrl[6])
        buf["dll_deg"][k] = float(x_ctrl[8])
        buf["dr_deg"][k] = float(x_ctrl[10])
        buf["nz_g"][k] = nz_g
        buf["mach"][k] = float(y[y_mach])
        buf["alt_m"][k] = float(y[y_alt])

        if k == n_steps:
            break

        ctrl_8, _, _, _, _, x_ctrl = tm107580_fcs_step(
            dc_pilot=dc_p, dw_pilot=dw_p, dp_pilot=dp_p, dlsb_com=dlsb_p,
            alpha_deg=float(y[y_alpha]), beta_deg=float(y[y_beta]),
            p_deg_s=p_d, q_deg_s=q_d, r_deg_s=r_d, nz_g=nz_g,
            phi_rad=phi_rad, theta_rad=theta_rad,
            qbar_psf=float(y[y_qbar]) * PA2PSF,
            mach=float(y[y_mach]), v_fps=float(y[y_tas]) / FT2M,
            x_ctrl=x_ctrl, dt=dt, duf_offset=duf_offset,
        )
        k1 = eval_plant_rhs(t, x, ctrl_8)
        k2 = eval_plant_rhs(t + 0.5 * dt, x + 0.5 * dt * k1, ctrl_8)
        k3 = eval_plant_rhs(t + 0.5 * dt, x + 0.5 * dt * k2, ctrl_8)
        k4 = eval_plant_rhs(t + dt, x + dt * k3, ctrl_8)
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        x[6:10] /= np.linalg.norm(x[6:10])
    wall_s = time.perf_counter() - t0_wall

    return {"key": spec.key, "title": spec.title, "t_end": t_final, "wall_s": wall_s, "rtf": t_final / max(wall_s, 1e-12), "t": ts, **buf}


def render_appf_overlay(spec: AppFCaseSpec, data: dict[str, Any], out_path: Path) -> bool:
    meta_path = OVERLAY_DIR / "meta.json"
    if not meta_path.exists():
        return False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    labels = {
        "alpha_deg": "α [deg]", "beta_deg": "β [deg]",
        "p_deg_s": "p [deg/s]", "q_deg_s": "q [deg/s]", "r_deg_s": "r [deg/s]",
        "de_cmd_deg": "δ_e,cmd [deg]", "da_cmd_deg": "δ_a,cmd [deg]", "dr_cmd_deg": "δ_r,cmd [deg]",
        "dle_deg": "δ_wf,L [deg]", "dul_deg": "δ_bfu,L [deg]", "dll_deg": "δ_bfl,L [deg]",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 7.6), dpi=140)
    for ax, (chan_key, png_name, title) in zip(axes.ravel(), spec.overlay_files):
        m = meta[png_name]
        extent = m["extent"]
        img = plt.imread(OVERLAY_DIR / png_name)
        ax.imshow(
            img, cmap="gray", vmin=0.0, vmax=1.0,
            extent=extent, aspect="auto", alpha=0.58, zorder=0, interpolation="bilinear",
        )
        ax.plot(data["t"], data[chan_key], color="#0284c7", lw=2.0, alpha=0.93, label="Rumoca unified_hl20", zorder=3)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Time [s]")
        ax.set_ylabel(labels.get(chan_key, chan_key))
        ax.legend(fontsize=8, loc="best", framealpha=0.88)
    fig.suptitle(f"NASA TM-107580 Appendix F Overlay — {spec.title}", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return True


def run_all_appf_overlays(fig_dir: Path | None = None, *, dt: float = 0.005) -> dict[str, dict[str, Any]]:
    vp = load_hl20_params()
    aero = HL20AeroModel()
    plant = CPlant.from_build("unified_hl20")
    out: dict[str, dict[str, Any]] = {}
    for spec in APPF_CASES:
        data = simulate_appf_case(spec, plant=plant, aero=aero, vp=vp, dt=dt)
        plot_written = None
        if fig_dir is not None:
            p = fig_dir / spec.plot_name
            if render_appf_overlay(spec, data, p):
                plot_written = p.name
        prim_key = spec.overlay_files[0][0]
        prim = data[prim_key]
        out[spec.key] = {
            "key": spec.key,
            "trim_key": spec.trim_key,
            "maneuver": spec.maneuver,
            "title": spec.title,
            "t_end_s": float(data["t_end"]),
            "mach0": float(data["mach"][0]),
            "alt0_m": float(data["alt_m"][0]),
            "alpha0_deg": float(data["alpha_deg"][0]),
            "alpha_peak_deg": float(data["alpha_deg"][np.argmax(np.abs(data["alpha_deg"] - data["alpha_deg"][0]))]),
            "beta_peak_deg": float(data["beta_deg"][np.argmax(np.abs(data["beta_deg"]))]),
            "p_peak_deg_s": float(data["p_deg_s"][np.argmax(np.abs(data["p_deg_s"]))]),
            "q_peak_deg_s": float(data["q_deg_s"][np.argmax(np.abs(data["q_deg_s"]))]),
            "r_peak_deg_s": float(data["r_deg_s"][np.argmax(np.abs(data["r_deg_s"]))]),
            "de0_deg": float(data["de_cmd_deg"][0]),
            "prim_key": prim_key,
            "prim_peak": float(prim[np.argmax(np.abs(prim - prim[0]))]),
            "wall_s": float(data["wall_s"]),
            "rtf": float(data["rtf"]),
            "all_finite": bool(all(np.all(np.isfinite(data[k])) for k in ("alpha_deg", "beta_deg", "p_deg_s", "q_deg_s", "r_deg_s", "de_cmd_deg", "da_cmd_deg", "dr_cmd_deg"))),
            "plot": plot_written,
        }
    return out


if __name__ == "__main__":
    res = run_all_appf_overlays(REPO_ROOT / "results" / "plots")
    for k, v in res.items():
        print(
            f"[appf] {k:12s} M0={v['mach0']:.2f} a_pk={v['alpha_peak_deg']:5.2f}° b_pk={v['beta_peak_deg']:+5.2f}° "
            f"p_pk={v['p_peak_deg_s']:+6.2f} q_pk={v['q_peak_deg_s']:+6.2f} r_pk={v['r_peak_deg_s']:+5.2f} "
            f"({v['wall_s']*1e3:.0f} ms, {v['rtf']:.0f}× RT)"
        )
