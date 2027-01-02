#!/usr/bin/env python3
"""Extract deskewed, tick-calibrated subplot crops from NASA TM-107580 Appendix F PDF.

Reads `validation/reentry/ref_images/Real-time_simulation_model_of_the_HL-20_lifting_bo.pdf`
and writes compact grayscale overlay PNGs + `meta.json` under
`validation/reentry/ref_images/overlays/` for Matplotlib `ax.imshow(..., zorder=0)` plots.

Covers ALL 12 Appendix F maneuvers (4 maneuvers × 3 trim cases, 4 panels each = 48 crops):
- Trim Case 0 (300 KEAS, 10,000 ft): Pitch (F-3..22), Roll (F-23..42), Yaw (F-43..62), SB (F-63..82)
- Trim Case 2 (Mach 2, 58,700 ft):   Pitch (F-83..102), Roll (F-103..122), Yaw (F-123..142), SB (F-143..162)
- Trim Case 4 (Mach 4, 104,000 ft):  Pitch (F-163..182), Roll (F-183..202), Yaw (F-203..222), SB (F-223..242)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from pypdf import PdfReader
from scipy.ndimage import rotate

REPO_ROOT = Path(__file__).resolve().parent.parent
REF_DIR = REPO_ROOT / "validation" / "reentry" / "ref_images"
PDF_PATH = REF_DIR / "Real-time_simulation_model_of_the_HL-20_lifting_bo.pdf"
OVERLAY_DIR = REF_DIR / "overlays"

# (pdf_page_1idx, box_idx, out_name, label, expected_ticks, t_end_s)
PANEL_SPECS: list[tuple[int, int, str, str, list[float], float]] = [
    # --- Trim Case 0: 300 KEAS, 10,000 ft ---
    # Pitch pulse (AFT, 10 s)
    (237, 0, "t0_pitch_alpha.png", "F-5 (ALPDEG)", [6.4, 6.2, 6.0, 5.8, 5.6], 10.0),
    (241, 1, "t0_pitch_q.png", "F-9 (QDEG)", [1.0, 0.5, 0.0, -0.5], 10.0),
    (252, 0, "t0_pitch_decmd.png", "F-20 (DECMD)", [6.0, 5.5, 5.0, 4.5, 4.0], 10.0),
    (253, 0, "t0_pitch_dle.png", "F-21 (DLE)", [5.5, 5.0, 4.5], 10.0),
    # Roll pulse (RIGHT, 10 s)
    (257, 1, "t0_roll_beta.png", "F-25 (BETADEG)", [0.4, 0.2, 0.0], 10.0),
    (261, 0, "t0_roll_p.png", "F-29 (PDEG)", [8.0, 6.0, 4.0, 2.0, 0.0, -2.0], 10.0),
    (261, 2, "t0_roll_r.png", "F-29 (RDEG)", [0.8, 0.6, 0.4, 0.2, 0.0, -0.2], 10.0),
    (272, 1, "t0_roll_dacmd.png", "F-40 (DACMD)", [10.0, 0.0, -10.0], 10.0),
    # Yaw pulse (RIGHT, 10 s)
    (277, 1, "t0_yaw_beta.png", "F-45 (BETADEG)", [0.0, -1.0, -2.0, -3.0], 10.0),
    (281, 0, "t0_yaw_p.png", "F-49 (PDEG)", [30.0, 20.0, 10.0, 0.0], 10.0),
    (281, 2, "t0_yaw_r.png", "F-49 (RDEG)", [6.0, 4.0, 2.0, 0.0], 10.0),
    (292, 2, "t0_yaw_drcmd.png", "F-60 (DRCMD)", [2.0, 0.0, -2.0, -4.0, -6.0], 10.0),
    # Speedbrake pulse (3 s extend, 20 s)
    (297, 0, "t0_sb_alpha.png", "F-65 (ALPDEG)", [7.5, 7.0, 6.5, 6.0, 5.5], 20.0),
    (301, 1, "t0_sb_q.png", "F-69 (QDEG)", [2.0, 1.0, 0.0, -1.0, -2.0, -3.0], 20.0),
    (312, 0, "t0_sb_decmd.png", "F-80 (DECMD)", [10.0, 8.0, 6.0, 4.0, 2.0], 20.0),
    (314, 2, "t0_sb_dll.png", "F-82 (DLL)", [60.0, 40.0, 20.0, 0.0], 20.0),
    # --- Trim Case 2: Mach 2.0, 58,700 ft ---
    # Pitch pulse (FWD, 10 s)
    (317, 0, "t2_pitch_alpha.png", "F-85 (ALPDEG)", [6.0, 5.5, 5.0], 10.0),
    (321, 1, "t2_pitch_q.png", "F-89 (QDEG)", [0.5, 0.0, -0.5, -1.0, -1.5], 10.0),
    (332, 0, "t2_pitch_decmd.png", "F-100 (DECMD)", [-20.0, -22.0, -24.0, -26.0, -28.0], 10.0),
    (333, 0, "t2_pitch_dle.png", "F-101 (DLE)", [-21.0, -22.0, -23.0, -24.0], 10.0),
    # Roll pulse (RIGHT, 10 s)
    (337, 1, "t2_roll_beta.png", "F-105 (BETADEG)", [0.1, 0.0, -0.1, -0.2], 10.0),
    (341, 0, "t2_roll_p.png", "F-109 (PDEG)", [6.0, 4.0, 2.0, 0.0, -2.0], 10.0),
    (341, 2, "t2_roll_r.png", "F-109 (RDEG)", [0.6, 0.4, 0.2, 0.0], 10.0),
    (352, 1, "t2_roll_dacmd.png", "F-120 (DACMD)", [10.0, 5.0, 0.0, -5.0, -10.0], 10.0),
    # Yaw pulse (RIGHT, 10 s)
    (357, 1, "t2_yaw_beta.png", "F-125 (BETADEG)", [1.0, 0.0, -1.0, -2.0], 10.0),
    (361, 0, "t2_yaw_p.png", "F-129 (PDEG)", [80.0, 60.0, 40.0, 20.0, 0.0, -20.0], 10.0),
    (361, 2, "t2_yaw_r.png", "F-129 (RDEG)", [6.0, 4.0, 2.0, 0.0], 10.0),
    (372, 2, "t2_yaw_drcmd.png", "F-140 (DRCMD)", [4.0, 2.0, 0.0, -2.0, -4.0, -6.0], 10.0),
    # Speedbrake pulse (3 s extend, 20 s)
    (377, 0, "t2_sb_alpha.png", "F-145 (ALPDEG)", [6.0, 4.0, 2.0], 20.0),
    (381, 1, "t2_sb_q.png", "F-149 (QDEG)", [2.0, 0.0, -2.0, -4.0], 20.0),
    (392, 0, "t2_sb_decmd.png", "F-160 (DECMD)", [-20.0, -25.0, -30.0, -35.0, -40.0], 20.0),
    (394, 2, "t2_sb_dll.png", "F-162 (DLL)", [60.0, 40.0, 20.0, 0.0], 20.0),
    # --- Trim Case 4: Mach 4.0, 104,000 ft ---
    # Pitch pulse (AFT, 10 s)
    (397, 0, "t4_pitch_alpha.png", "F-165 (ALPDEG)", [18.5, 18.0, 17.5, 17.0], 10.0),
    (401, 1, "t4_pitch_q.png", "F-169 (QDEG)", [1.5, 1.0, 0.5, 0.0, -0.5], 10.0),
    (412, 0, "t4_pitch_decmd.png", "F-180 (DECMD)", [10.0, 5.0, 0.0, -5.0], 10.0),
    (413, 0, "t4_pitch_dle.png", "F-181 (DLE)", [5.0, 0.0, -5.0], 10.0),
    # Roll pulse (RIGHT, 10 s)
    (417, 1, "t4_roll_beta.png", "F-185 (BETADEG)", [0.05, 0.0, -0.05, -0.10, -0.15], 10.0),
    (421, 0, "t4_roll_p.png", "F-189 (PDEG)", [1.0, 0.5, 0.0, -0.5], 10.0),
    (421, 2, "t4_roll_r.png", "F-189 (RDEG)", [0.20, 0.15, 0.10, 0.05, 0.0], 10.0),
    (432, 1, "t4_roll_dacmd.png", "F-200 (DACMD)", [4.0, 2.0, 0.0, -2.0], 10.0),
    # Yaw pulse (RIGHT, 10 s; rudder effectiveness ~0 at M=4 -> show α, q, δe, δr)
    (437, 0, "t4_yaw_alpha.png", "F-205 (ALPDEG)", [17.0, 16.8, 16.6], 10.0),
    (441, 1, "t4_yaw_q.png", "F-209 (QDEG)", [0.05, 0.0, -0.05, -0.10, -0.15, -0.20], 10.0),
    (452, 0, "t4_yaw_decmd.png", "F-220 (DECMD)", [4.0, 2.0, 0.0, -2.0], 10.0),
    (452, 2, "t4_yaw_drcmd.png", "F-220 (DRCMD)", [0.0, -2.0, -4.0, -6.0], 10.0),
    # Speedbrake pulse (3 s extend, 20 s)
    (457, 0, "t4_sb_alpha.png", "F-225 (ALPDEG)", [15.0, 10.0, 5.0], 20.0),
    (461, 1, "t4_sb_q.png", "F-229 (QDEG)", [5.0, 0.0, -5.0, -10.0], 20.0),
    (472, 0, "t4_sb_decmd.png", "F-240 (DECMD)", [0.0, -50.0], 20.0),
    (474, 2, "t4_sb_dll.png", "F-242 (DLL)", [60.0, 40.0, 20.0, 0.0], 20.0),
]


def _deskew_angle(ink_bin: np.ndarray) -> float:
    best_a, best_s = 0.0, -1.0
    small = ink_bin[::2, ::2]
    for a in np.linspace(-2.8, 2.8, 113):
        r = rotate(small, a, reshape=False, order=0)
        s = float(np.var(r.sum(axis=1)))
        if s > best_s:
            best_s, best_a = s, float(a)
    return best_a


def _group_indices(idx: np.ndarray, gap: int = 8) -> list[int]:
    groups: list[list[int]] = []
    for v in idx:
        if not groups or int(v) > groups[-1][-1] + gap:
            groups.append([int(v)])
        else:
            groups[-1].append(int(v))
    return [int(round(np.mean(g))) for g in groups]


def _detect_boxes(gray: np.ndarray) -> tuple[float, np.ndarray, list[tuple[int, int, int, int]]]:
    h, w = gray.shape
    ink = (gray < 180).astype(np.float32)
    ang = _deskew_angle(ink)
    rot = rotate(gray, ang, reshape=False, order=1, cval=255)
    ink_r = (rot < 180).astype(np.float32)

    h_pos = _group_indices(np.where(ink_r.mean(axis=1) > 0.45)[0], gap=10)
    boxes: list[tuple[int, int, int, int]] = []
    for i in range(len(h_pos) - 1):
        y0, y1 = h_pos[i], h_pos[i + 1]
        if y1 - y0 < int(0.10 * h):
            continue
        band = ink_r[y0 + 15 : y1 - 15, :]
        v_pos = _group_indices(np.where(band.mean(axis=0) > 0.45)[0], gap=10)
        v_in = [x for x in v_pos if int(0.06 * w) < x < int(0.94 * w)]
        if len(v_in) >= 2:
            boxes.append((v_in[0], y0, v_in[-1], y1))
    return ang, rot, boxes


def _find_left_ticks(rot: np.ndarray, box: tuple[int, int, int, int]) -> list[float]:
    x0, y0, _x1, y1 = box
    strip = (rot[y0:y1, max(0, x0 - 42) : max(0, x0 - 10)] < 180).astype(np.float32)
    trows = np.where(strip.mean(axis=1) > 0.35)[0]
    groups: list[list[int]] = []
    for r in trows:
        if not groups or int(r) > groups[-1][-1] + 10:
            groups.append([int(r)])
        else:
            groups[-1].append(int(r))
    return [float(np.mean(g)) for g in groups]


def extract_all(pdf_path: Path = PDF_PATH, out_dir: Path = OVERLAY_DIR) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove legacy crops from earlier layouts
    for old in out_dir.glob("*.png"):
        old.unlink()

    reader = PdfReader(str(pdf_path))
    cache: dict[int, tuple[float, np.ndarray, list[tuple[int, int, int, int]]]] = {}
    meta: dict[str, Any] = {}
    errors: list[str] = []

    for pnum, box_idx, out_name, label, ticks, t_end in PANEL_SPECS:
        if pnum not in cache:
            gray = np.array(reader.pages[pnum - 1].images[0].image.convert("L"))
            cache[pnum] = _detect_boxes(gray)
        ang, rot, boxes = cache[pnum]
        if box_idx >= len(boxes):
            errors.append(f"Page {pnum} ({label}): expected box {box_idx}, found {len(boxes)}: {boxes}")
            continue
        box = boxes[box_idx]
        x0, y0, x1, y1 = box
        box_h = y1 - y0
        t_px = _find_left_ticks(rot, box)
        if len(t_px) != len(ticks):
            errors.append(f"{out_name} ({label}): found {len(t_px)} ticks {t_px} vs expected {len(ticks)} {ticks}")
            continue
        m, b = np.polyfit(t_px, ticks, 1)
        y_top = float(b)
        y_bot = float(m * box_h + b)

        crop = Image.fromarray(np.clip(rot[y0:y1, x0:x1], 0, 255).astype(np.uint8))
        if crop.width > 960:
            new_h = int(round(crop.height * (960.0 / crop.width)))
            crop = crop.resize((960, new_h), Image.Resampling.LANCZOS)
        crop.save(out_dir / out_name, optimize=True)
        meta[out_name] = {
            "pdf_page": pnum,
            "label": label,
            "extent": [0.0, t_end, y_bot, y_top],
            "deskew_deg": ang,
            "box": [x0, y0, x1, y1],
            "tick_px": t_px,
            "ticks": ticks,
        }
        print(f"[appf] {out_name:22s} p{pnum:3d} ang={ang:+.2f}° extent=[0,{t_end:.0f},{y_bot:.2f},{y_top:.2f}] ({(out_dir/out_name).stat().st_size//1024} KB)")

    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if errors:
        print("\nTICK/BOX MISMATCHES:")
        for e in errors:
            print("  -", e)
        raise SystemExit(1)
    print(f"\n[appf] extracted {len(meta)} panels cleanly.")
    return meta


if __name__ == "__main__":
    extract_all()
