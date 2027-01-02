#!/usr/bin/env python3
"""Cross-simulator check: NASA TM-107580 Trim Case 0 pitch pulse on Rumoca `unified_hl20`
vs. the checked-in `DyadLang/HL20Demo` `TestHL20FullSystem_pitchpulse` reference snapshots.

Note: `DyadLang/HL20Demo` publishes no `LICENSE` file (default copyright / all rights
reserved). This script lives strictly in the Example / Benchmark track (Section 6).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.py.hl20_appf import APPF_SPECS, simulate_appf_case

DYAD_SNAP_JSON = REPO_ROOT / "params" / "cases" / "reentry" / "dyad_trim0_pitchpulse.json"
DEFAULT_PLOT = REPO_ROOT / "results" / "plots" / "hl20_trim0_vs_dyad.png"


def run_trim0_vs_dyad(
    plot_out: Path | None = DEFAULT_PLOT,
    dt: float = 0.005,
) -> dict[str, Any]:
    snap = json.loads(DYAD_SNAP_JSON.read_text(encoding="utf-8"))
    t_ref = np.asarray(snap["t"], dtype=np.float64)
    t_end = float(t_ref[-1])

    spec0 = APPF_SPECS[0]
    sim = simulate_appf_case(spec0, dt=dt, t_end=t_end)
    ts = sim["t"]
    wall_s = float(sim["wall_s"])

    channels = {
        "alpha_deg": (sim["alpha_deg"], np.asarray(snap["alpha_deg"], dtype=np.float64), "α [deg]"),
        "q_deg_s": (sim["q_deg_s"], np.asarray(snap["q_deg_s"], dtype=np.float64), "q [deg/s]"),
        "de_cmd_deg": (sim["de_cmd_deg"], np.asarray(snap["de_cmd_deg"], dtype=np.float64), "δ_e,cmd [deg]"),
        "dle_deg": (sim["dle_deg"], np.asarray(snap["dle_deg"], dtype=np.float64), "δ_wf,L [deg]"),
        "nz_g": (sim["nz_g"], np.asarray(snap["nz_g"], dtype=np.float64), "n_z [g]"),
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
            ax.plot(t_ref, ref, color="#f97316", lw=2.0, ls="--", label="Dyad HL20Demo")
            ax.plot(t_ref, val_i, color="#0284c7", lw=1.7, label="Rumoca unified_hl20")
            ax.set_title(f"{lbl}  (RMSE={errors[key]['rmse']:.3f})")
            ax.set_xlabel("Time [s]")
            ax.set_ylabel(lbl)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
        ax_txt = flat[5]
        ax_txt.axis("off")
        lines = [
            "Rumoca vs. DyadLang/HL20Demo",
            "Trim Case 0 (300 KEAS, 10,000 ft)",
            "Aft pitch pulse: t ∈ [1, 2] s",
            "",
        ]
        for key, (_sig, _ref, lbl) in channels.items():
            e = errors[key]
            lines.append(f"{lbl:14s}  RMSE={e['rmse']:.3e}  Max={e['max_abs']:.3e}")
        lines += [
            "",
            f"Rumoca wall: {wall_s*1e3:.1f} ms ({t_end/wall_s:.0f}× RT)",
            "Dyad snapshot: no LICENSE file",
        ]
        ax_txt.text(0.02, 0.90, "\n".join(lines), va="top", family="monospace", fontsize=8.5)
        fig.suptitle("Trim Case 0 Cross-Simulator Comparison: Rumoca unified_hl20 vs. DyadLang/HL20Demo", fontsize=11)
        fig.tight_layout()
        fig.savefig(plot_out)
        plt.close(fig)

    return {
        "case": "Trim Case 0 (300 KEAS, 10,000 ft)",
        "source": snap["source"],
        "sim_s": t_end,
        "wall_s": wall_s,
        "rtf": t_end / max(wall_s, 1e-12),
        "errors": errors,
        "plot": plot_out.name if plot_out else None,
    }


if __name__ == "__main__":
    res = run_trim0_vs_dyad(plot_out=DEFAULT_PLOT)
    print(f"[trim0-dyad] wall={res['wall_s']*1e3:.1f} ms ({res['rtf']:.0f}x RT)")
    for k, e in res["errors"].items():
        print(f"  {k:12s}  RMSE={e['rmse']:.4e}  max={e['max_abs']:.4e}")
