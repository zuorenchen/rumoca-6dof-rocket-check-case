"""Validation plots for NASA HL-20 reentry check-cases (24 static shots, trim, pulses, glide)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sim.py.hl20_trim0_dyad import run_trim0_vs_dyad

REF_IMAGES_DIR = Path(__file__).resolve().parent / "ref_images"
APPF_SCANS = (
    ("appf_f04", "hl20_appf_f04_velocities.png"),
    ("appf_f05", "hl20_appf_f05_flow_angles.png"),
    ("appf_f07", "hl20_appf_f07_euler_angles.png"),
    ("appf_f09", "hl20_appf_f09_angular_rates.png"),
    ("appf_f20", "hl20_appf_f20_fcs_commands.png"),
    ("appf_f21", "hl20_appf_f21_surface_pos.png"),
)


def generate_reentry_plots(results_dir: Path, fig_dir: Path) -> dict[str, str]:
    """Generate HL-20 reentry validation plots into ``fig_dir``; return relative names."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((results_dir / "hl20_summary.json").read_text(encoding="utf-8"))
    out: dict[str, str] = {}

    # 1) 24 DAVE-ML static shot max residual + trim envelope (L/D & elevon/upper flap)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=150)
    shots = summary["static_shots"]["rows"]
    ax = axes[0]
    idxs = [r["index"] for r in shots]
    errs = [max(r["errs"].values(), default=1e-18) for r in shots]
    ax.semilogy(idxs, [max(e, 1e-17) for e in errs], "o-", color="#38bdf8", lw=1.6, ms=4, label="Max |ΔC|")
    ax.axhline(1e-6, color="#f87171", ls="--", lw=1.2, label="NASA tol (1e-6)")
    ax.set_title("HL-20 DAVE-ML 24 Static Shots")
    ax.set_xlabel("Static Shot Index")
    ax.set_ylabel("Max Coefficient Residual")
    ax.set_ylim(1e-17, 1e-5)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    trims = summary["trim_envelope"]
    ms = [r["mach"] for r in trims]
    ax = axes[1]
    ax.plot(ms, [r["L_over_D"] for r in trims], "o-", color="#34d399", lw=1.8, ms=5, label="L/D")
    ax.set_title("Trimmed Glide Ratio (1-g)")
    ax.set_xlabel("Mach Number")
    ax.set_ylabel("L/D")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(ms, [r["de_deg"] for r in trims], "o-", color="#fbbf24", lw=1.8, ms=5, label="δ_wf (elevon)")
    ax.plot(ms, [r["dbfu_deg"] for r in trims], "s--", color="#a78bfa", lw=1.5, ms=4, label="δ_bfu (assist)")
    ax.axhline(-30.0, color="#94a3b8", ls=":", lw=1.0)
    ax.set_title("Trim Control Deflections")
    ax.set_xlabel("Mach Number")
    ax.set_ylabel("Deflection [deg]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    p1 = fig_dir / "hl20_static_and_trim.png"
    fig.savefig(p1)
    plt.close(fig)
    out["static_trim"] = p1.name

    # 2) Pitch-pulse dynamic responses (M=0.8, 2.0, 4.0)
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.2), dpi=150, sharex=True)
    for col, (key, title) in enumerate([("M0p8", "Mach 0.8 (AFT pulse)"), ("M2p0", "Mach 2.0 (FWD pulse)"), ("M4p0", "Mach 4.0 (AFT pulse)")]):
        d = np.load(results_dir / f"hl20_pulse_{key}.npz")
        axes[0, col].plot(d["t"], d["alpha_deg"], color="#38bdf8", lw=1.8)
        axes[0, col].axvspan(1.0, 2.0, color="#f59e0b", alpha=0.18, label="Stick pulse")
        axes[0, col].set_title(title)
        axes[0, col].set_ylabel("α [deg]" if col == 0 else "")
        axes[0, col].grid(True, alpha=0.3)
        axes[1, col].plot(d["t"], d["q_deg_s"], color="#34d399", lw=1.8)
        axes[1, col].axvspan(1.0, 2.0, color="#f59e0b", alpha=0.18)
        axes[1, col].set_xlabel("Time [s]")
        axes[1, col].set_ylabel("q [deg/s]" if col == 0 else "")
        axes[1, col].grid(True, alpha=0.3)
    fig.suptitle("HL-20 Closed-Loop Pitch-Pulse Responses (TM-107580 Appendix F style)", fontsize=11)
    fig.tight_layout()
    p2 = fig_dir / "hl20_pitch_pulses.png"
    fig.savefig(p2)
    plt.close(fig)
    out["pulses"] = p2.name

    # 3) Full M=4.0 -> 0.55 reentry glide
    g = np.load(results_dir / "hl20_entry_glide.npz")
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=150)
    axes[0].plot(g["t"], g["alt_m"] / 1000.0, color="#38bdf8", lw=1.8)
    axes[0].set_title("Reentry Glide Altitude")
    axes[0].set_xlabel("Time [s]")
    axes[0].set_ylabel("Altitude [km]")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(g["t"], g["mach"], color="#fbbf24", lw=1.8)
    axes[1].set_title("Mach Profile (4.0 → Subsonic)")
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel("Mach")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(g["t"], g["alpha_deg"], color="#34d399", lw=1.8, label="α [deg]")
    axes[2].plot(g["t"], g["de_deg"], color="#a78bfa", lw=1.3, alpha=0.85, label="δ_wf [deg]")
    axes[2].set_title("AoA & Elevon During Glide")
    axes[2].set_xlabel("Time [s]")
    axes[2].set_ylabel("Angle [deg]")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    p3 = fig_dir / "hl20_entry_glide.png"
    fig.savefig(p3)
    plt.close(fig)
    out["glide"] = p3.name

    # 4) Public-domain NASA TM-107580 Appendix F visual reference scans (no digitization)
    for key, fname in APPF_SCANS:
        src = REF_IMAGES_DIR / fname
        if src.exists():
            dst = fig_dir / fname
            shutil.copy2(src, dst)
            out[key] = dst.name

    # 5) Trim Case 0 aft pitch-pulse comparison vs DyadLang/HL20Demo + NASA scan overlay
    p4 = fig_dir / "hl20_trim0_vs_dyad.png"
    p5 = fig_dir / "hl20_appf_overlay.png"
    run_trim0_vs_dyad(plot_out=p4, overlay_out=p5)
    out["trim0_vs_dyad"] = p4.name
    if p5.exists():
        out["appf_overlay"] = p5.name
    return out


if __name__ == "__main__":
    generate_reentry_plots(Path("results/reentry"), Path("results/plots"))
