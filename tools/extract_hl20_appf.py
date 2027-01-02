#!/usr/bin/env python3
"""Extract deskewed, tick-calibrated subplot crops from NASA TM-107580 Appendix F PDF.

Reads `validation/reentry/ref_images/Real-time_simulation_model_of_the_HL-20_lifting_bo.pdf`
and writes compact grayscale overlay PNGs + `meta.json` under
`validation/reentry/ref_images/overlays/` for Matplotlib `ax.imshow(..., zorder=0)` plots.

Covers the 3 Appendix F pitch-pulse regimes across 4 signals each (12 panels total):
- Trim Case 0 (300 KEAS, 10,000 ft, AFT pitch pulse): F-5, F-9, F-20, F-21
- Trim Case 2 (Mach 2, 58,700 ft, FWD pitch pulse):  F-85, F-89, F-100, F-101
- Trim Case 4 (Mach 4, 104,000 ft, AFT pitch pulse): F-165, F-169, F-180, F-181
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

# (pdf_page_1idx, box_idx, out_name, label, expected_ticks)
PANEL_SPECS: list[tuple[int, int, str, str, list[float]]] = [
    # Trim Case 0: 300 KEAS, 10,000 ft (AFT pitch stick pulse)
    (237, 0, "t0_f05_alpha.png", "F-5 (ALPDEG)", [6.4, 6.2, 6.0, 5.8, 5.6]),
    (241, 1, "t0_f09_q.png", "F-9 (QDEG)", [1.0, 0.5, 0.0, -0.5]),
    (252, 0, "t0_f20_decmd.png", "F-20 (DECMD)", [6.0, 5.5, 5.0, 4.5, 4.0]),
    (253, 0, "t0_f21_dle.png", "F-21 (DLE)", [5.5, 5.0, 4.5]),
    # Trim Case 2: Mach 2, 58,700 ft (FWD pitch stick pulse)
    (317, 0, "t2_f85_alpha.png", "F-85 (ALPDEG)", [6.0, 5.5, 5.0]),
    (321, 1, "t2_f89_q.png", "F-89 (QDEG)", [0.5, 0.0, -0.5, -1.0, -1.5]),
    (332, 0, "t2_f100_decmd.png", "F-100 (DECMD)", [-20.0, -22.0, -24.0, -26.0, -28.0]),
    (333, 0, "t2_f101_dle.png", "F-101 (DLE)", [-21.0, -22.0, -23.0, -24.0]),
    # Trim Case 4: Mach 4, 104,000 ft (AFT pitch stick pulse)
    (397, 0, "t4_f165_alpha.png", "F-165 (ALPDEG)", [18.5, 18.0, 17.5, 17.0]),
    (401, 1, "t4_f169_q.png", "F-169 (QDEG)", [1.5, 1.0, 0.5, 0.0, -0.5]),
    (412, 0, "t4_f180_decmd.png", "F-180 (DECMD)", [10.0, 5.0, 0.0, -5.0]),
    (413, 0, "t4_f181_dle.png", "F-181 (DLE)", [5.0, 0.0, -5.0]),
]


def _deskew_angle(ink_bin: np.ndarray) -> float:
    best_a, best_s = 0.0, -1.0
    # Downsample 2x for fast, accurate angle search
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
    # Check tick marks protruding left of the vertical axis border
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
    reader = PdfReader(str(pdf_path))
    cache: dict[int, tuple[float, np.ndarray, list[tuple[int, int, int, int]]]] = {}
    meta: dict[str, Any] = {}

    for pnum, box_idx, out_name, label, ticks in PANEL_SPECS:
        if pnum not in cache:
            gray = np.array(reader.pages[pnum - 1].images[0].image.convert("L"))
            cache[pnum] = _detect_boxes(gray)
        ang, rot, boxes = cache[pnum]
        if box_idx >= len(boxes):
            raise RuntimeError(f"Page {pnum} ({label}): expected box {box_idx}, found {len(boxes)}: {boxes}")
        box = boxes[box_idx]
        x0, y0, x1, y1 = box
        box_h = y1 - y0
        t_px = _find_left_ticks(rot, box)
        if len(t_px) != len(ticks):
            raise RuntimeError(
                f"{out_name} ({label}): found {len(t_px)} ticks {t_px} vs expected {len(ticks)} {ticks}"
            )
        m, b = np.polyfit(t_px, ticks, 1)
        y_top = float(b)
        y_bot = float(m * box_h + b)

        # Downscale width to <= 1040 px so PNG stays ~20 KB with crisp grid lines
        crop = Image.fromarray(np.clip(rot[y0:y1, x0:x1], 0, 255).astype(np.uint8))
        if crop.width > 1040:
            new_h = int(round(crop.height * (1040.0 / crop.width)))
            crop = crop.resize((1040, new_h), Image.Resampling.LANCZOS)
        crop.save(out_dir / out_name, optimize=True)
        meta[out_name] = {
            "pdf_page": pnum,
            "label": label,
            "extent": [0.0, 10.0, y_bot, y_top],
            "deskew_deg": ang,
            "box": [x0, y0, x1, y1],
            "tick_px": t_px,
            "ticks": ticks,
        }
        print(f"[appf] {out_name:20s} p{pnum} ang={ang:+.2f}° extent=[0,10,{y_bot:.3f},{y_top:.3f}] ({(out_dir/out_name).stat().st_size//1024} KB)")

    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


if __name__ == "__main__":
    extract_all()
