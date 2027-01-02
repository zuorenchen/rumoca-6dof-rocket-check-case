"""Validation plots for all 17 NASA NESC 2023 Lunar check-cases on `unified_lunar`."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_lunar_plots(results_dir: Path, fig_dir: Path) -> dict[str, str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((results_dir / "lunar_summary.json").read_text(encoding="utf-8"))
    out: dict[str, str] = {}

    # 1) Max position & attitude error summary across all 17 lunar cases
    scored = [r for r in summary if "max_pos_err_m" in r]
    if scored:
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.2), dpi=150)
        labels = [r["case_id"].replace("Lunar_", "") for r in scored]
        x = np.arange(len(labels))
        pos_errs = [max(r["max_pos_err_m"], 1e-12) for r in scored]
        att_errs = [max(r["max_att_err_deg"], 1e-12) for r in scored]

        axes[0].bar(x, pos_errs, color="#38bdf8")
        axes[0].set_yscale("log")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        axes[0].set_ylabel("Max |Δr| vs NASA sim_07 [m]")
        axes[0].set_title("NESC 2023 Lunar Position Error (17 Cases)")
        axes[0].grid(True, axis="y", alpha=0.3)

        axes[1].bar(x, att_errs, color="#34d399")
        axes[1].set_yscale("log")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        axes[1].set_ylabel("Max |Δθ| vs NASA sim_07 [deg]")
        axes[1].set_title("NESC 2023 Lunar Attitude Error (17 Cases)")
        axes[1].grid(True, axis="y", alpha=0.3)

        fig.tight_layout()
        p1 = fig_dir / "lunar_summary_errors.png"
        fig.savefig(p1)
        plt.close(fig)
        out["summary"] = p1.name

    # 2) Representative orbits: Lunar_03 (320x320 LLO), Lunar_08 (7-day NRHO), Lunar_09b (moment profile)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=150)
    if (results_dir / "lunar_03.npz").exists():
        d3 = np.load(results_dir / "lunar_03.npz")
        r_km = np.linalg.norm(d3["r_mi"], axis=1) / 1000.0
        axes[0].plot(d3["t"] / 3600.0, r_km - 1737.4, color="#38bdf8", lw=1.6)
        axes[0].set_title("Lunar 03: GRAIL 320×320 Altitude")
        axes[0].set_xlabel("Elapsed Time [h]")
        axes[0].set_ylabel("IAU-2015 Altitude [km]")
        axes[0].grid(True, alpha=0.3)

    if (results_dir / "lunar_08.npz").exists():
        d8 = np.load(results_dir / "lunar_08.npz")
        r8 = d8["r_mi"] / 1000.0
        axes[1].plot(r8[:, 1], r8[:, 2], color="#fbbf24", lw=1.6)
        axes[1].plot([0], [0], "o", color="#e2e8f0", ms=6, label="Moon")
        axes[1].set_title("Lunar 08: 7-day NRHO (MI Y–Z)")
        axes[1].set_xlabel("Y [km]")
        axes[1].set_ylabel("Z [km]")
        axes[1].axis("equal")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(fontsize=8)

    if (results_dir / "lunar_09b.npz").exists():
        d9 = np.load(results_dir / "lunar_09b.npz")
        axes[2].plot(d9["t"] / 3600.0, d9["w_deg_s"][:, 0], lw=1.2, label="ωx")
        axes[2].plot(d9["t"] / 3600.0, d9["w_deg_s"][:, 1], lw=1.2, label="ωy")
        axes[2].plot(d9["t"] / 3600.0, d9["w_deg_s"][:, 2], lw=1.2, label="ωz")
        axes[2].set_title("Lunar 09b: Angular Rates (12-Phase Torque)")
        axes[2].set_xlabel("Elapsed Time [h]")
        axes[2].set_ylabel("ω_b [deg/s]")
        axes[2].grid(True, alpha=0.3)
        axes[2].legend(fontsize=8)

    fig.tight_layout()
    p2 = fig_dir / "lunar_orbits_and_attitude.png"
    fig.savefig(p2)
    plt.close(fig)
    out["orbits"] = p2.name
    return out


if __name__ == "__main__":
    generate_lunar_plots(Path("results/lunar"), Path("results/plots"))
