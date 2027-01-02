#!/usr/bin/env python3
"""Cross-simulator check: NASA TM-107580 Trim Case 0 pitch pulse on Rumoca `unified_hl20`
vs. the public `DyadLang/HL20Demo` `TestHL20FullSystem_pitchpulse` reference snapshots.
"""

from __future__ import annotations

import json
import math
import sys
import time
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

DYAD_SNAP_JSON = REPO_ROOT / "params" / "cases" / "reentry" / "dyad_trim0_pitchpulse.json"
OVERLAY_DIR = REPO_ROOT / "validation" / "reentry" / "ref_images" / "overlays"
DEFAULT_PLOT = REPO_ROOT / "results" / "plots" / "hl20_trim0_vs_dyad.png"
DEFAULT_OVERLAY_PLOT = REPO_ROOT / "results" / "plots" / "hl20_appf_overlay.png"


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def _dyad_pitch_law_and_mixer_step(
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
) -> tuple[np.ndarray, float, np.ndarray]:
    """Exact TM-107580 Sec. 4.1 NZQ PitchControl + SpeedControl + HL20Mixer (matches DyadLang/HL20Demo).

    Controller state ``x_ctrl`` = [qdegf, gamdotf, detrim, dle, dre, dul, dur, dll, dlr, dr].
    """
    qdegf, gamdotf, detrim, dle, dre, dul, dur, dll, dlr, dr = [float(v) for v in x_ctrl]

    # PitchControl parameters (from HL20Demo/dyad/Controllers.dyad)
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

    # SpeedControl + HL20Mixer (zero roll/yaw commands for Trim Case 0 pitch pulse)
    dsbcmd = 0.0375 * dlsb_com * dlsb_com
    dsb_l = _clip(dsbcmd, 0.0, 60.0)
    sb_y = (-dsb_l + 10.0) if dsb_l > 15.0 else (-0.333 * dsb_l)
    duf_y = (decmd + 15.0) if decmd < -15.0 else 0.0
    dlf_y = (decmd - 15.0) if decmd > 15.0 else 0.0

    cmd_7 = np.array(
        [
            _clip(decmd, -30.0, 30.0),
            _clip(decmd, -30.0, 30.0),
            _clip(sb_y + duf_y, -60.0, 0.0),
            _clip(sb_y + duf_y, -60.0, 0.0),
            _clip(dsb_l + dlf_y, 0.0, 60.0),
            _clip(dsb_l + dlf_y, 0.0, 60.0),
            0.0,
        ],
        dtype=np.float64,
    )

    # Advance 3 PitchControl filter states + 7 rate-limited first-order actuators (T=0.05s, ±20 deg/s)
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


def run_trim0_vs_dyad(
    plot_out: Path | None = DEFAULT_PLOT,
    overlay_out: Path | None = None,
    dt: float = 0.005,
) -> dict[str, Any]:
    snap = json.loads(DYAD_SNAP_JSON.read_text(encoding="utf-8"))
    t_ref = np.asarray(snap["t"], dtype=np.float64)
    t_end = float(t_ref[-1])

    vp = load_hl20_params()
    aero = HL20AeroModel()
    plant = CPlant.from_build("unified_hl20")
    p_vec = make_hl20_plant_params(plant, vp, earth_omega=0.0)
    p_ptr = plant.dptr(p_vec)

    slot_cl = plant.p_slot("CL_hl20_in")
    y_alpha = plant.y_slot("alpha_deg")
    y_beta = plant.y_slot("beta_deg")
    y_mach = plant.y_slot("mach")
    y_tas = plant.y_slot("tas_m_s")
    y_alt = plant.y_slot("alt_m")
    y_qbar = plant.y_slot("qbar_Pa")
    y_rpy = plant.y_slot("euler_rpy_deg")
    y_faero = plant.y_slot("F_aero_b")

    # Exact Trim Case 0 IC from DyadLang/HL20Demo/dyad/HL20Vehicle.dyad:
    # p3_0 = -3048 m (10,000 ft), v_ned = [170.678, 0, 52.18176] m/s, q = [0.9950556, 0, -0.09932, 0]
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
    x = np.concatenate([r0, v0, q0, w0])
    # [qdegf, gamdotf, detrim, dle, dre, dul, dur, dll, dlr, dr]
    x_ctrl = np.array([0.0, 0.0, 5.5, 5.5, 5.5, -6.42, -6.42, 16.42, 16.42, 0.0], dtype=np.float64)
    ctrl_8 = np.array([-6.42, -6.42, 16.42, 16.42, 5.5, 5.5, 0.0, 0.0], dtype=np.float64)

    dx_buf = np.zeros(plant.n_state, dtype=np.float64)
    dx_ptr = plant.dptr(dx_buf)
    mass_kg = float(vp.mass_kg)
    pa2psf = (FT2M * FT2M) / 4.4482216152605

    def eval_plant_rhs(t_s: float, x_s: np.ndarray, c8: np.ndarray) -> tuple[np.ndarray, Any]:
        y = plant.refresh_ptr(t_s, x_s, p_ptr)
        coeffs = aero.eval_si(
            alpha_deg=float(y[y_alpha]),
            beta_deg=float(y[y_beta]),
            mach=float(y[y_mach]),
            omega_b_rad_s=x_s[10:13],
            tas_m_s=float(y[y_tas]),
            alt_m=float(y[y_alt]),
            controls_deg=c8,
        )
        p_vec[slot_cl : slot_cl + 6] = coeffs
        plant.rhs_into_ptr(t_s, x_s, p_ptr, dx_ptr)
        y = plant.refresh_ptr(t_s, x_s, p_ptr)
        return dx_buf.copy(), y

    n_steps = int(round(t_end / dt))
    ts = np.zeros(n_steps + 1, dtype=np.float64)
    hist_alpha = np.zeros(n_steps + 1, dtype=np.float64)
    hist_q = np.zeros(n_steps + 1, dtype=np.float64)
    hist_decmd = np.zeros(n_steps + 1, dtype=np.float64)
    hist_dle = np.zeros(n_steps + 1, dtype=np.float64)
    hist_nz = np.zeros(n_steps + 1, dtype=np.float64)

    t0_wall = time.perf_counter()
    for k in range(n_steps + 1):
        t = k * dt
        ts[k] = t
        y = plant.refresh_ptr(t, x, p_ptr)
        coeffs = aero.eval_si(
            alpha_deg=float(y[y_alpha]),
            beta_deg=float(y[y_beta]),
            mach=float(y[y_mach]),
            omega_b_rad_s=x[10:13],
            tas_m_s=float(y[y_tas]),
            alt_m=float(y[y_alt]),
            controls_deg=ctrl_8,
        )
        p_vec[slot_cl : slot_cl + 6] = coeffs
        y = plant.refresh_ptr(t, x, p_ptr)
        fz_aero = float(y[y_faero + 2])
        nz_g = -fz_aero / (mass_kg * G0_STD)
        dc_pilot = 1.0 if (1.0 <= t < 2.0) else 0.0
        phi_rad = math.radians(float(y[y_rpy]))
        theta_rad = math.radians(float(y[y_rpy + 1]))
        q_deg_s = math.degrees(float(x[11]))
        r_deg_s = math.degrees(float(x[12]))

        # Record signals
        _, decmd_now, _ = _dyad_pitch_law_and_mixer_step(
            dc_pilot=dc_pilot,
            dlsb_com=20.925,
            q_deg_s=q_deg_s,
            r_deg_s=r_deg_s,
            nz_g=nz_g,
            phi_rad=phi_rad,
            theta_rad=theta_rad,
            qbar_psf=float(y[y_qbar]) * pa2psf,
            mach=float(y[y_mach]),
            v_fps=float(y[y_tas]) / FT2M,
            x_ctrl=x_ctrl,
            dt=0.0,
        )
        hist_alpha[k] = float(y[y_alpha])
        hist_q[k] = q_deg_s
        hist_decmd[k] = decmd_now
        hist_dle[k] = float(x_ctrl[3])
        hist_nz[k] = nz_g

        if k == n_steps:
            break

        # Advance controller (Euler) and plant (RK4)
        ctrl_8, _, x_ctrl = _dyad_pitch_law_and_mixer_step(
            dc_pilot=dc_pilot,
            dlsb_com=20.925,
            q_deg_s=q_deg_s,
            r_deg_s=r_deg_s,
            nz_g=nz_g,
            phi_rad=phi_rad,
            theta_rad=theta_rad,
            qbar_psf=float(y[y_qbar]) * pa2psf,
            mach=float(y[y_mach]),
            v_fps=float(y[y_tas]) / FT2M,
            x_ctrl=x_ctrl,
            dt=dt,
        )
        k1, _ = eval_plant_rhs(t, x, ctrl_8)
        k2, _ = eval_plant_rhs(t + 0.5 * dt, x + 0.5 * dt * k1, ctrl_8)
        k3, _ = eval_plant_rhs(t + 0.5 * dt, x + 0.5 * dt * k2, ctrl_8)
        k4, _ = eval_plant_rhs(t + dt, x + dt * k3, ctrl_8)
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        x[6:10] /= np.linalg.norm(x[6:10])
    wall_s = time.perf_counter() - t0_wall

    # Interpolate onto exact Dyad snapshot timestamps
    channels = {
        "alpha_deg": (hist_alpha, np.asarray(snap["alpha_deg"], dtype=np.float64), "α [deg]"),
        "q_deg_s": (hist_q, np.asarray(snap["q_deg_s"], dtype=np.float64), "q [deg/s]"),
        "de_cmd_deg": (hist_decmd, np.asarray(snap["de_cmd_deg"], dtype=np.float64), "δ_e,cmd [deg]"),
        "dle_deg": (hist_dle, np.asarray(snap["dle_deg"], dtype=np.float64), "δ_wf,L [deg]"),
        "nz_g": (hist_nz, np.asarray(snap["nz_g"], dtype=np.float64), "n_z [g]"),
    }
    errors: dict[str, dict[str, float]] = {}
    for key, (sig, ref, _lbl) in channels.items():
        val_i = np.interp(t_ref, ts, sig)
        diff = val_i - ref
        errors[key] = {
            "max_abs": float(np.max(np.abs(diff))),
            "rmse": float(np.sqrt(np.mean(diff * diff))),
        }

    if plot_out is not None:
        plot_out.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.2), dpi=150)
        flat = axes.ravel()
        for ax, (key, (sig, ref, lbl)) in zip(flat, channels.items()):
            val_i = np.interp(t_ref, ts, sig)
            ax.plot(t_ref, ref, color="#94a3b8", lw=2.4, ls="--", label="Dyad HL20Demo")
            ax.plot(t_ref, val_i, color="#38bdf8", lw=1.6, label="Rumoca unified_hl20")
            ax.set_title(f"{lbl}  (RMSE={errors[key]['rmse']:.3f})")
            ax.set_xlabel("Time [s]")
            ax.set_ylabel(lbl)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
        # 6th panel: residual table summary
        ax_txt = flat[5]
        ax_txt.axis("off")
        lines = [
            "Rumoca vs. Dyad HL20Demo",
            "Trim Case 0 (300 KEAS, 10,000 ft)",
            "Aft pitch pulse: t ∈ [1, 2] s",
            "",
        ]
        for key, (_sig, _ref, lbl) in channels.items():
            e = errors[key]
            lines.append(f"{lbl:14s}  RMSE={e['rmse']:.3e}  Max={e['max_abs']:.3e}")
        lines += ["", f"Rumoca wall: {wall_s*1e3:.1f} ms ({t_end/wall_s:.0f}× RT)"]
        ax_txt.text(0.02, 0.90, "\n".join(lines), va="top", family="monospace", fontsize=8.5)
        fig.suptitle("NASA TM-107580 Appendix F Trim Case 0: Rumoca unified_hl20 vs. DyadLang/HL20Demo", fontsize=11)
        fig.tight_layout()
        fig.savefig(plot_out)
        plt.close(fig)

    if overlay_out is not None and (OVERLAY_DIR / "meta.json").exists():
        meta = json.loads((OVERLAY_DIR / "meta.json").read_text(encoding="utf-8"))
        overlay_specs = [
            ("alpha_deg", "overlay_f05_alpha.png", "α [deg] over TM-107580 F-5 (ALPDEG)"),
            ("q_deg_s", "overlay_f09_q.png", "q [deg/s] over TM-107580 F-9 (QDEG)"),
            ("de_cmd_deg", "overlay_f20_decmd.png", "δ_e,cmd [deg] over TM-107580 F-20 (DECMD)"),
            ("dle_deg", "overlay_f21_dle.png", "δ_wf,L [deg] over TM-107580 F-21 (DLE)"),
        ]
        overlay_out.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), dpi=150)
        for ax, (key, png_name, title) in zip(axes.ravel(), overlay_specs):
            sig, ref, lbl = channels[key]
            m = meta[png_name]
            extent = m["extent"]  # [x0, x1, y_bot, y_top]
            img = plt.imread(OVERLAY_DIR / png_name)
            ax.imshow(
                img,
                cmap="gray",
                vmin=0.0,
                vmax=1.0,
                extent=extent,
                aspect="auto",
                alpha=0.55,
                zorder=0,
                interpolation="bilinear",
            )
            ax.plot(t_ref, ref, color="#f97316", lw=1.6, ls="--", label="Dyad HL20Demo", zorder=2)
            ax.plot(ts, sig, color="#0284c7", lw=1.8, alpha=0.92, label="Rumoca unified_hl20", zorder=3)
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Time [s]")
            ax.set_ylabel(lbl)
            ax.legend(fontsize=8, loc="best", framealpha=0.85)
        fig.suptitle(
            "NASA TM-107580 Appendix F Scans Overlaid Behind Matplotlib Curves (Trim Case 0: 300 KEAS, 10,000 ft)",
            fontsize=11.5,
        )
        fig.tight_layout()
        fig.savefig(overlay_out)
        plt.close(fig)

    return {
        "case": "Trim Case 0 (300 KEAS, 10,000 ft)",
        "source": snap["source"],
        "sim_s": t_end,
        "wall_s": wall_s,
        "rtf": t_end / max(wall_s, 1e-12),
        "errors": errors,
        "plot": plot_out.name if plot_out else None,
        "overlay_plot": overlay_out.name if overlay_out else None,
    }


if __name__ == "__main__":
    res = run_trim0_vs_dyad(plot_out=DEFAULT_PLOT, overlay_out=DEFAULT_OVERLAY_PLOT)
    print(f"[trim0-dyad] wall={res['wall_s']*1e3:.1f} ms ({res['rtf']:.0f}x RT)")
    for k, e in res["errors"].items():
        print(f"  {k:12s}  RMSE={e['rmse']:.4e}  max={e['max_abs']:.4e}")
