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

from sim.py.hl20_appf import APPF_CASES, OVERLAY_DIR, simulate_appf_case

DYAD_SNAP_JSON = REPO_ROOT / "params" / "cases" / "reentry" / "dyad_trim0_pitchpulse.json"
DEFAULT_PLOT = REPO_ROOT / "results" / "plots" / "hl20_trim0_vs_dyad.png"


def _trace_nasa_curve(png_path: Path, extent: list[float], t_grid: np.ndarray) -> np.ndarray | None:
    """Optically trace the continuous dark plot curve from a deskewed, tick-calibrated scan crop.

    Uses only the scanned image pixels (no simulation prior): finds dark ink, removes the
    outer box frame, keeps the single connected component spanning the widest horizontal
    range (the plot trace, discarding isolated dotted-grid specks), and picks a continuous
    row centerline per column with a small jump-suppression median filter.
    """
    if not png_path.exists():
        return None
    from scipy import ndimage

    img = plt.imread(png_path)
    if img.ndim == 3:
        img = img[..., :3].mean(axis=2)
    h, w = img.shape
    x0, x1, y_bot, y_top = extent

    ink = img < 0.72
    ink[:6, :] = False
    ink[-6:, :] = False
    ink[:, :6] = False
    ink[:, -6:] = False

    # Dilate slightly vertically/horizontally (1 px) so steep jumps/faint strokes stay connected,
    # then select the connected component with largest horizontal span (always the trace itself).
    lbl, n_comp = ndimage.label(ndimage.binary_dilation(ink, structure=np.ones((3, 3), dtype=bool)))
    best_mask = None
    best_span = 0
    if n_comp > 0:
        for cid in range(1, n_comp + 1):
            ys_c, xs_c = np.where(lbl == cid)
            if xs_c.size < 20:
                continue
            span = int(xs_c.max() - xs_c.min())
            if span > best_span:
                best_span = span
                best_mask = ink & (lbl == cid)
    if best_mask is None or best_span < int(0.6 * w):
        return None

    # First pass: column centerline = median of pixels in best_mask per column; where multiple
    # clusters exist (e.g. trace momentarily touching a grid dot), pick the cluster closest
    # to the previous tracked row.
    rows_raw = np.full(w, np.nan, dtype=np.float64)
    prev_r: float | None = None
    for col in range(w):
        rs = np.where(best_mask[:, col])[0]
        if rs.size == 0:
            continue
        if prev_r is not None and rs.size > 1:
            # Split into contiguous vertical runs
            breaks = np.where(np.diff(rs) > 3)[0] + 1
            runs = np.split(rs, breaks)
            # Keep the run whose center is closest to prev_r
            best_run = min(runs, key=lambda run: abs(float(np.mean(run)) - prev_r))
            r_sel = float(np.median(best_run))
        else:
            r_sel = float(np.median(rs))
        rows_raw[col] = r_sel
        prev_r = r_sel

    valid = np.isfinite(rows_raw)
    if np.count_nonzero(valid) < int(0.5 * w):
        return None
    # Fill tiny gaps by linear interpolation over column index, then mild 5-px median filter
    # to discard single-column dot-touch glitches while preserving sharp edges like DECMD steps.
    cols = np.arange(w, dtype=np.float64)
    row_full = np.interp(cols, cols[valid], rows_raw[valid])
    row_filt = ndimage.median_filter(row_full, size=5, mode="nearest")

    xs = np.linspace(x0, x1, w)
    ys_val = y_top + (row_filt / max(h - 1, 1)) * (y_bot - y_top)
    return np.interp(t_grid, xs, ys_val)


def run_trim0_vs_dyad(
    plot_out: Path | None = DEFAULT_PLOT,
    dt: float = 0.005,
) -> dict[str, Any]:
    snap = json.loads(DYAD_SNAP_JSON.read_text(encoding="utf-8"))
    t_ref = np.asarray(snap["t"], dtype=np.float64)
    t_end = float(t_ref[-1])

    spec0 = APPF_CASES[0]
    sim = simulate_appf_case(spec0, dt=dt, t_end=t_end)
    ts = sim["t"]
    wall_s = float(sim["wall_s"])

    channels = {
        "alpha_deg": (sim["alpha_deg"], np.asarray(snap["alpha_deg"], dtype=np.float64), "α [deg]", "t0_pitch_alpha.png", "F-5 (ALPDEG)"),
        "q_deg_s": (sim["q_deg_s"], np.asarray(snap["q_deg_s"], dtype=np.float64), "q [deg/s]", "t0_pitch_q.png", "F-9 (QDEG)"),
        "de_cmd_deg": (sim["de_cmd_deg"], np.asarray(snap["de_cmd_deg"], dtype=np.float64), "δ_e,cmd [deg]", "t0_pitch_decmd.png", "F-20 (DECMD)"),
        "dle_deg": (sim["dle_deg"], np.asarray(snap["dle_deg"], dtype=np.float64), "δ_wf,L [deg]", "t0_pitch_dle.png", "F-21 (DLE)"),
        "nz_g": (sim["nz_g"], np.asarray(snap["nz_g"], dtype=np.float64), "n_z [g]", None, None),
    }

    meta_path = OVERLAY_DIR / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    errors: dict[str, dict[str, float]] = {}
    errors_vs_nasa: dict[str, dict[str, float]] = {}
    nasa_traces: dict[str, np.ndarray] = {}

    for key, (sig, ref, _lbl, ov_png, _ov_lbl) in channels.items():
        val_i = np.interp(t_ref, ts, sig)
        diff = val_i - ref
        errors[key] = {
            "max_abs": float(np.max(np.abs(diff))),
            "rmse": float(np.sqrt(np.mean(diff * diff))),
        }
        if ov_png and ov_png in meta:
            tr = _trace_nasa_curve(OVERLAY_DIR / ov_png, meta[ov_png]["extent"], t_ref)
            if tr is not None:
                nasa_traces[key] = tr
                dr = val_i - tr
                dd = ref - tr
                errors_vs_nasa[key] = {
                    "rumoca_rmse": float(np.sqrt(np.mean(dr * dr))),
                    "rumoca_max": float(np.max(np.abs(dr))),
                    "dyad_rmse": float(np.sqrt(np.mean(dd * dd))),
                    "dyad_max": float(np.max(np.abs(dd))),
                }

    if plot_out is not None:
        plot_out.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(2, 2, figsize=(13.2, 7.8), dpi=145)
        for ax, key in zip(axes.ravel(), ("alpha_deg", "q_deg_s", "de_cmd_deg", "dle_deg")):
            sig, ref, lbl, ov_png, ov_lbl = channels[key]
            m = meta.get(ov_png) if ov_png else None
            if m is not None and ov_png is not None and (OVERLAY_DIR / ov_png).exists():
                ext = m["extent"]
                img = plt.imread(OVERLAY_DIR / ov_png)
                ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0, extent=ext, aspect="auto", alpha=0.45, zorder=0, interpolation="bilinear")
                ax.set_xlim(ext[0], ext[1])
                ax.set_ylim(ext[2], ext[3])
            if key in nasa_traces:
                ax.plot(t_ref, nasa_traces[key], color="#111827", lw=1.4, ls=":", label=f"NASA {ov_lbl} (traced)", zorder=2)
            ax.plot(t_ref, ref, color="#f97316", lw=1.9, ls="--", label="Dyad HL20Demo", zorder=3)
            ax.plot(ts, sig, color="#0284c7", lw=1.9, label="Rumoca unified_hl20", zorder=4)
            en = errors_vs_nasa.get(key)
            if en:
                ax.set_title(f"{lbl} vs {ov_lbl}  (RMSE vs NASA: Rumoca={en['rumoca_rmse']:.3f}, Dyad={en['dyad_rmse']:.3f})", fontsize=9.2)
            else:
                ax.set_title(f"{lbl} vs {ov_lbl}", fontsize=9.5)
            ax.set_xlabel("Time [s]")
            ax.set_ylabel(lbl)
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=7.8, loc="best", framealpha=0.88)
        fig.suptitle("Trim Case 0 (300 KEAS, 10,000 ft, AFT pitch pulse): Rumoca vs. DyadLang/HL20Demo vs. NASA TM-107580", fontsize=11)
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
        "errors_vs_nasa": errors_vs_nasa,
        "plot": plot_out.name if plot_out else None,
    }


if __name__ == "__main__":
    res = run_trim0_vs_dyad(plot_out=DEFAULT_PLOT)
    print(f"[trim0-dyad] wall={res['wall_s']*1e3:.1f} ms ({res['rtf']:.0f}x RT)")
    for k, e in res["errors"].items():
        en = res["errors_vs_nasa"].get(k)
        nasa_s = f" | vs NASA: R={en['rumoca_rmse']:.4f} D={en['dyad_rmse']:.4f}" if en else ""
        print(f"  {k:12s}  R-D RMSE={e['rmse']:.4e}{nasa_s}")
