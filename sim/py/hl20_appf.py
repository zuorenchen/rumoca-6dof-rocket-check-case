#!/usr/bin/env python3
"""NASA TM-107580 Appendix F dynamic check-case runner & scan-overlay plotter.

Runs the three Appendix F longitudinal pitch-stick pulse maneuvers on the lean
13-state `unified_hl20` plant coupled with `libhl20_aero.so` and the TM-107580
Sec. 4.1 NZQ PitchControl + SpeedControl + HL20Mixer:
  - Trim Case 0: 300 KEAS, 10,000 ft  (AFT pulse, t ∈ [1, 2] s) -> F-5, F-9, F-20, F-21
  - Trim Case 2: Mach 2.0, 58,700 ft  (FWD pulse, t ∈ [1, 2] s) -> F-85, F-89, F-100, F-101
  - Trim Case 4: Mach 4.0, 104,000 ft (AFT pulse, t ∈ [1, 2] s) -> F-165, F-169, F-180, F-181

Note on Trim Case 4 altitude: Appendix F index (F-1) prints "105,000 feet",
while the actual check-case plot headers (F-163..F-182) run at 104,000 ft.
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
from sim.py.hl20_trim import make_hl20_plant_params, solve_hl20_trim
from sim.py.ic_builder import build_eci_ic
from sim.py.plant_wrapper import CPlant

OVERLAY_DIR = REPO_ROOT / "validation" / "reentry" / "ref_images" / "overlays"
PA2PSF = (FT2M * FT2M) / 4.4482216152605


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def tm107580_fcs_step(
    *,
    dc_pilot: float,
    dlsb_com: float,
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
) -> tuple[np.ndarray, float, np.ndarray]:
    """TM-107580 Sec. 4.1 NZQ PitchControl + SpeedControl + HL20Mixer step.

    Controller state ``x_ctrl`` = [qdegf, gamdotf, detrim, dle, dre, dul, dur, dll, dlr, dr].
    Returns ``(ctrl_8_deg, decmd_deg, x_ctrl_next)`` where ``ctrl_8_deg`` is ordered
    ``[DBFUL, DBFUR, DBFLL, DBFLR, DWFL, DWFR, DRUD, DLG]``.
    """
    qdegf, gamdotf, detrim, dle, dre, dul, dur, dll, dlr, dr = [float(v) for v in x_ctrl]

    # PitchControl constants (TM-107580 Sec. 4.1, manual SAS)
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

    decmd = _clip(deq + degc + detrim, -30.0, 30.0)

    # SpeedControl + HL20Mixer (symmetric pitch pulse: zero roll/yaw commands)
    dsbcmd = 0.0375 * dlsb_com * dlsb_com
    dsb_l = _clip(dsbcmd, 0.0, 60.0)
    sb_y = (-dsb_l + 10.0) if dsb_l > 15.0 else (-0.333 * dsb_l)
    duf_y = (decmd + 15.0) if decmd < -15.0 else 0.0
    dlf_y = (decmd - 15.0) if decmd > 15.0 else 0.0

    cmd_7 = np.array(
        [
            _clip(decmd, -30.0, 30.0),
            _clip(decmd, -30.0, 30.0),
            _clip(sb_y + duf_y + duf_offset, -60.0, 0.0),
            _clip(sb_y + duf_y + duf_offset, -60.0, 0.0),
            _clip(dsb_l + dlf_y, 0.0, 60.0),
            _clip(dsb_l + dlf_y, 0.0, 60.0),
            0.0,
        ],
        dtype=np.float64,
    )

    qdegf_n = qdegf + ((qcoord - qdegf) / fqbt) * dt
    gamdotf_n = gamdotf + ((gamdot - gamdotf) / fnzt) * dt
    detrim_n = detrim + ((dle - detrim) / fatt) * dt

    act = np.array([dle, dre, dul, dur, dll, dlr, dr], dtype=np.float64)
    lo = (-30.0, -30.0, -60.0, -60.0, 0.0, 0.0, -30.0)
    hi = (30.0, 30.0, 0.0, 0.0, 60.0, 60.0, 30.0)
    for i in range(7):
        rate = _clip((cmd_7[i] - act[i]) / 0.05, -20.0, 20.0)
        act[i] = _clip(act[i] + rate * dt, lo[i], hi[i])

    x_ctrl_n = np.array([qdegf_n, gamdotf_n, detrim_n, *act], dtype=np.float64)
    ctrl_8 = np.array([act[2], act[3], act[4], act[5], act[0], act[1], act[6], 0.0], dtype=np.float64)
    return ctrl_8, float(decmd), x_ctrl_n


@dataclass(frozen=True)
class AppFPulseSpec:
    key: str
    title: str
    stick_sign: float
    dlsb_com: float
    overlay_files: tuple[tuple[str, str, str], ...]  # (channel_key, overlay_png, panel_title)
    plot_name: str


APPF_SPECS: tuple[AppFPulseSpec, ...] = (
    AppFPulseSpec(
        key="trim0",
        title="Trim Case 0: 300 KEAS, 10,000 ft (AFT Pitch Stick Pulse, t ∈ [1, 2] s)",
        stick_sign=+1.0,
        dlsb_com=20.925,
        overlay_files=(
            ("alpha_deg", "t0_f05_alpha.png", "α [deg] vs F-5 (ALPDEG)"),
            ("q_deg_s", "t0_f09_q.png", "q [deg/s] vs F-9 (QDEG)"),
            ("de_cmd_deg", "t0_f20_decmd.png", "δ_e,cmd [deg] vs F-20 (DECMD)"),
            ("dle_deg", "t0_f21_dle.png", "δ_wf,L [deg] vs F-21 (DLE)"),
        ),
        plot_name="hl20_appf_overlay_trim0.png",
    ),
    AppFPulseSpec(
        key="trim2",
        title="Trim Case 2: Mach 2.0, 58,700 ft (FWD Pitch Stick Pulse, t ∈ [1, 2] s)",
        stick_sign=-1.0,
        dlsb_com=0.0,
        overlay_files=(
            ("alpha_deg", "t2_f85_alpha.png", "α [deg] vs F-85 (ALPDEG)"),
            ("q_deg_s", "t2_f89_q.png", "q [deg/s] vs F-89 (QDEG)"),
            ("de_cmd_deg", "t2_f100_decmd.png", "δ_e,cmd [deg] vs F-100 (DECMD)"),
            ("dle_deg", "t2_f101_dle.png", "δ_wf,L [deg] vs F-101 (DLE)"),
        ),
        plot_name="hl20_appf_overlay_trim2.png",
    ),
    AppFPulseSpec(
        key="trim4",
        title="Trim Case 4: Mach 4.0, 104,000 ft (AFT Pitch Stick Pulse, t ∈ [1, 2] s)",
        stick_sign=+1.0,
        dlsb_com=0.0,
        overlay_files=(
            ("alpha_deg", "t4_f165_alpha.png", "α [deg] vs F-165 (ALPDEG)"),
            ("q_deg_s", "t4_f169_q.png", "q [deg/s] vs F-169 (QDEG)"),
            ("de_cmd_deg", "t4_f180_decmd.png", "δ_e,cmd [deg] vs F-180 (DECMD)"),
            ("dle_deg", "t4_f181_dle.png", "δ_wf,L [deg] vs F-181 (DLE)"),
        ),
        plot_name="hl20_appf_overlay_trim4.png",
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
) -> tuple[np.ndarray, float]:
    """Solve 1-D elevon trim (q̇ = 0) at exact NASA Appendix F (M, alt, α, γ, δ_bfu)."""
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

    # Bisection on qdot(de) over [-30, 30] deg (monotonic pitch moment, zero scipy needed)
    def qdot(de: float) -> float:
        y = plant.refresh_ptr(0.0, x0, p_ptr)
        c8 = np.array([dbfu_deg, dbfu_deg, 0.0, 0.0, de, de, 0.0, 0.0], dtype=np.float64)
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
    spec: AppFPulseSpec,
    plant: CPlant,
    aero: HL20AeroModel,
    vp: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    if spec.key == "trim0":
        # NASA TM-107580 Appendix F Trim Case 0 IC (10,000 ft, 300 KEAS, α=5.6°, γ=-17.0°)
        theta0_deg = math.degrees(2.0 * math.atan2(-0.09932, 0.9950556))
        r0, v0, q0, w0 = build_eci_ic(
            0.0,
            0.0,
            3048.0 / FT2M,
            (170.678 / FT2M, 0.0, 52.18176 / FT2M),
            (0.0, theta0_deg, 0.0),
            (0.0, 0.0, 0.0),
            rotating_earth=False,
        )
        x0 = np.concatenate([r0, v0, q0, w0])
        x_ctrl = np.array([0.0, 0.0, 5.5, 5.5, 5.5, -6.42, -6.42, 16.42, 16.42, 0.0], dtype=np.float64)
        ctrl_8 = np.array([-6.42, -6.42, 16.42, 16.42, 5.5, 5.5, 0.0, 0.0], dtype=np.float64)
        return x0, x_ctrl, ctrl_8, 0.0

    if spec.key == "trim2":
        # NASA TM-107580 F-83..F-102: Mach 2.0, 58,700 ft, α=6.0°, γ=-14.0°, δ_bfu=-37.2°
        dbfu = -37.2
        x0, de = _solve_fixed_flight_trim(
            plant, aero, vp, mach=2.0, alt_ft=58700.0, alpha_deg=6.0, gamma_deg=-14.0, dbfu_deg=dbfu
        )
        duf_y0 = (de + 15.0) if de < -15.0 else 0.0
        duf_offset = dbfu - duf_y0
    else:
        # NASA TM-107580 F-163..F-182: Mach 4.0, 104,000 ft, α=17.0°, γ=-3.0°, δ_bfu=0°
        dbfu = 0.0
        x0, de = _solve_fixed_flight_trim(
            plant, aero, vp, mach=4.0, alt_ft=104000.0, alpha_deg=17.0, gamma_deg=-3.0, dbfu_deg=dbfu
        )
        duf_offset = 0.0

    x_ctrl = np.array([0.0, 0.0, de, de, de, dbfu, dbfu, 0.0, 0.0, 0.0], dtype=np.float64)
    ctrl_8 = np.array([dbfu, dbfu, 0.0, 0.0, de, de, 0.0, 0.0], dtype=np.float64)
    return x0, x_ctrl, ctrl_8, duf_offset


def simulate_appf_case(
    spec: AppFPulseSpec,
    plant: CPlant | None = None,
    aero: HL20AeroModel | None = None,
    vp: Any | None = None,
    *,
    dt: float = 0.005,
    t_end: float = 10.0,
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

    x, x_ctrl, ctrl_8, duf_offset = _initial_state_and_ctrl(spec, plant_u, aero_u, vp_u)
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

    n_steps = int(round(t_end / dt))
    ts = np.zeros(n_steps + 1, dtype=np.float64)
    hist_alpha = np.zeros(n_steps + 1, dtype=np.float64)
    hist_q = np.zeros(n_steps + 1, dtype=np.float64)
    hist_decmd = np.zeros(n_steps + 1, dtype=np.float64)
    hist_dle = np.zeros(n_steps + 1, dtype=np.float64)
    hist_nz = np.zeros(n_steps + 1, dtype=np.float64)
    hist_mach = np.zeros(n_steps + 1, dtype=np.float64)
    hist_alt = np.zeros(n_steps + 1, dtype=np.float64)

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
        dc_pilot = spec.stick_sign if (1.0 <= t < 2.0) else 0.0
        phi_rad = math.radians(float(y[y_rpy]))
        theta_rad = math.radians(float(y[y_rpy + 1]))
        q_deg_s = math.degrees(float(x[11]))
        r_deg_s = math.degrees(float(x[12]))

        _, decmd_now, _ = tm107580_fcs_step(
            dc_pilot=dc_pilot,
            dlsb_com=spec.dlsb_com,
            q_deg_s=q_deg_s,
            r_deg_s=r_deg_s,
            nz_g=nz_g,
            phi_rad=phi_rad,
            theta_rad=theta_rad,
            qbar_psf=float(y[y_qbar]) * PA2PSF,
            mach=float(y[y_mach]),
            v_fps=float(y[y_tas]) / FT2M,
            x_ctrl=x_ctrl,
            dt=0.0,
            duf_offset=duf_offset,
        )
        hist_alpha[k] = float(y[y_alpha])
        hist_q[k] = q_deg_s
        hist_decmd[k] = decmd_now
        hist_dle[k] = float(x_ctrl[3])
        hist_nz[k] = nz_g
        hist_mach[k] = float(y[y_mach])
        hist_alt[k] = float(y[y_alt])

        if k == n_steps:
            break

        ctrl_8, _, x_ctrl = tm107580_fcs_step(
            dc_pilot=dc_pilot,
            dlsb_com=spec.dlsb_com,
            q_deg_s=q_deg_s,
            r_deg_s=r_deg_s,
            nz_g=nz_g,
            phi_rad=phi_rad,
            theta_rad=theta_rad,
            qbar_psf=float(y[y_qbar]) * PA2PSF,
            mach=float(y[y_mach]),
            v_fps=float(y[y_tas]) / FT2M,
            x_ctrl=x_ctrl,
            dt=dt,
            duf_offset=duf_offset,
        )
        k1 = eval_plant_rhs(t, x, ctrl_8)
        k2 = eval_plant_rhs(t + 0.5 * dt, x + 0.5 * dt * k1, ctrl_8)
        k3 = eval_plant_rhs(t + 0.5 * dt, x + 0.5 * dt * k2, ctrl_8)
        k4 = eval_plant_rhs(t + dt, x + dt * k3, ctrl_8)
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        x[6:10] /= np.linalg.norm(x[6:10])
    wall_s = time.perf_counter() - t0_wall

    return {
        "key": spec.key,
        "title": spec.title,
        "wall_s": wall_s,
        "rtf": t_end / max(wall_s, 1e-12),
        "t": ts,
        "alpha_deg": hist_alpha,
        "q_deg_s": hist_q,
        "de_cmd_deg": hist_decmd,
        "dle_deg": hist_dle,
        "nz_g": hist_nz,
        "mach": hist_mach,
        "alt_m": hist_alt,
    }


def render_appf_overlay(spec: AppFPulseSpec, data: dict[str, Any], out_path: Path) -> bool:
    meta_path = OVERLAY_DIR / "meta.json"
    if not meta_path.exists():
        return False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    labels = {
        "alpha_deg": "α [deg]",
        "q_deg_s": "q [deg/s]",
        "de_cmd_deg": "δ_e,cmd [deg]",
        "dle_deg": "δ_wf,L [deg]",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 7.8), dpi=150)
    for ax, (chan_key, png_name, title) in zip(axes.ravel(), spec.overlay_files):
        m = meta[png_name]
        extent = m["extent"]
        img = plt.imread(OVERLAY_DIR / png_name)
        ax.imshow(
            img,
            cmap="gray",
            vmin=0.0,
            vmax=1.0,
            extent=extent,
            aspect="auto",
            alpha=0.58,
            zorder=0,
            interpolation="bilinear",
        )
        ax.plot(data["t"], data[chan_key], color="#0284c7", lw=2.0, alpha=0.93, label="Rumoca unified_hl20", zorder=3)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Time [s]")
        ax.set_ylabel(labels[chan_key])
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
    for spec in APPF_SPECS:
        data = simulate_appf_case(spec, plant=plant, aero=aero, vp=vp, dt=dt)
        plot_written = None
        if fig_dir is not None:
            p = fig_dir / spec.plot_name
            if render_appf_overlay(spec, data, p):
                plot_written = p.name
        out[spec.key] = {
            "key": spec.key,
            "title": spec.title,
            "mach0": float(data["mach"][0]),
            "alt0_m": float(data["alt_m"][0]),
            "alpha0_deg": float(data["alpha_deg"][0]),
            "alpha_peak_deg": float(data["alpha_deg"][np.argmax(np.abs(data["alpha_deg"] - data["alpha_deg"][0]))]),
            "q_peak_deg_s": float(data["q_deg_s"][np.argmax(np.abs(data["q_deg_s"]))]),
            "de0_deg": float(data["de_cmd_deg"][0]),
            "dle0_deg": float(data["dle_deg"][0]),
            "wall_s": float(data["wall_s"]),
            "rtf": float(data["rtf"]),
            "all_finite": bool(all(np.all(np.isfinite(data[k])) for k in ("alpha_deg", "q_deg_s", "de_cmd_deg", "dle_deg", "nz_g"))),
            "plot": plot_written,
        }
    return out


if __name__ == "__main__":
    res = run_all_appf_overlays(REPO_ROOT / "results" / "plots")
    for k, v in res.items():
        print(
            f"[appf] {k}: M0={v['mach0']:.3f} alt0={v['alt0_m']:.0f}m a0={v['alpha0_deg']:.2f}° "
            f"a_pk={v['alpha_peak_deg']:.2f}° q_pk={v['q_peak_deg_s']:+.2f}°/s "
            f"de0={v['de0_deg']:.2f}° ({v['wall_s']*1e3:.0f} ms, {v['rtf']:.0f}x RT)"
        )
