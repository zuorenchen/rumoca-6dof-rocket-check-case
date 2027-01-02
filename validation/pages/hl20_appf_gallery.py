"""Dedicated HTML gallery builder for all 12 NASA TM-107580 Appendix F HL-20 overlay plots."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from validation.pages.html_utils import _esc, _fmt, _fmt_ms_auto, _fmt_rtf, _page_shell, _render_table

_TRIM_GROUPS: list[tuple[str, str, str]] = [
    ("trim0", "Trim Case 0 — 300 KEAS, 10,000 ft (Subsonic)", "Appendix F pages F-3..F-82"),
    ("trim2", "Trim Case 2 — Mach 2.0, 58,700 ft (Supersonic)", "Appendix F pages F-83..F-162"),
    ("trim4", "Trim Case 4 — Mach 4.0, 104,000 ft (High-Supersonic)", "Appendix F pages F-163..F-242 (F-1 index prints 105,000 ft)"),
]


def _build_hl20_appf_gallery(
    out_dir: Path,
    hl20: dict[str, Any] | None,
    has_plot_fn: Callable[[str], bool],
) -> int:
    """Write ``out_dir/hl20_appf/index.html`` with all Appendix F overlay plots; return case count."""
    appf = (hl20 or {}).get("appf_overlays") or {}
    if not isinstance(appf, dict) or not appf:
        return 0

    gallery_dir = out_dir / "hl20_appf"
    gallery_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[list[tuple[str, bool]]] = []
    for key, v in appf.items():
        summary_rows.append([
            (f'<a href="#{_esc(key)}"><code>{_esc(key)}</code></a>', False),
            (_esc(str(v.get("maneuver", ""))), False),
            (_fmt(v.get("mach0"), ".3f"), True),
            (_fmt(v.get("alt0_m"), ".0f"), True),
            (_fmt(v.get("alpha_peak_deg"), ".2f"), True),
            (_fmt(v.get("beta_peak_deg"), ".2f", signed=True), True),
            (_fmt(v.get("p_peak_deg_s"), ".2f", signed=True), True),
            (_fmt(v.get("q_peak_deg_s"), ".2f", signed=True), True),
            (_fmt(v.get("r_peak_deg_s"), ".2f", signed=True), True),
            (_fmt_ms_auto((v.get("wall_s") or 0.0) * 1e3), True),
            (_fmt_rtf(v.get("rtf")), True),
        ])

    body: list[str] = [
        '<p class="meta"><a href="../index.html#val-reentry">&larr; Back to Main Report (Section 4.2)</a></p>',
        "<h1>NASA HL-20 (TM-107580) Appendix F Overlay Gallery</h1>",
        (
            '<p class="note">All <strong>12 dynamic check-cases</strong> (4 maneuvers &times; 3 trim regimes, '
            '48 deskewed &amp; tick-calibrated subplot crops extracted from the Dec 1991 NASA TM-107580 PDF '
            'via <code>tools/extract_hl20_appf.py</code>). Blue traces show Rumoca <code>unified_hl20</code> '
            'coupled with <code>libhl20_aero.so</code> and the full 4-axis TM-107580 Sec. 4.1 + Appendix B-11 FCS.</p>'
        ),
        (
            '<div class="toc"><div class="toc-group"><strong>Jump to regime:</strong> '
            + " &middot; ".join(f'<a href="#{_esc(tk)}">{_esc(tk.upper())}</a>' for tk, _, _ in _TRIM_GROUPS)
            + "</div></div>"
        ),
        _render_table(
            [
                ("Case", False),
                ("Maneuver", False),
                ("Mach₀", True),
                ("Alt₀ [m]", True),
                ("α_peak [°]", True),
                ("β_peak [°]", True),
                ("p_peak [°/s]", True),
                ("q_peak [°/s]", True),
                ("r_peak [°/s]", True),
                ("Wall", True),
                ("RTF", True),
            ],
            summary_rows,
        ),
    ]

    count = 0
    for tk, heading, pages_note in _TRIM_GROUPS:
        items = [(k, v) for k, v in appf.items() if v.get("trim_key") == tk]
        if not items:
            continue
        body.append(f'<h2 id="{_esc(tk)}">{_esc(heading)}</h2>')
        body.append(f'<p class="note">{_esc(pages_note)}</p>')
        for k, v in items:
            plot_name = v.get("plot") or f"hl20_appf_overlay_{k}.png"
            rel = f"plots/{plot_name}"
            if not has_plot_fn(rel):
                continue
            count += 1
            title = str(v.get("title", k))
            metrics = (
                f'M₀={_fmt(v.get("mach0"), ".3f")}, '
                f'alt₀={_fmt(v.get("alt0_m"), ".0f")} m, '
                f'α_pk={_fmt(v.get("alpha_peak_deg"), ".2f")}°, '
                f'β_pk={_fmt(v.get("beta_peak_deg"), ".2f", signed=True)}°, '
                f'p_pk={_fmt(v.get("p_peak_deg_s"), ".2f", signed=True)}°/s, '
                f'q_pk={_fmt(v.get("q_peak_deg_s"), ".2f", signed=True)}°/s, '
                f'r_pk={_fmt(v.get("r_peak_deg_s"), ".2f", signed=True)}°/s '
                f'({_fmt_ms_auto((v.get("wall_s") or 0.0) * 1e3)}, {_fmt_rtf(v.get("rtf"))})'
            )
            body.append(
                f'<figure id="{_esc(k)}" style="margin-bottom:1.75rem;">'
                f'<a href="../{_esc(rel)}"><img src="../{_esc(rel)}" alt="{_esc(title)}" loading="lazy" style="width:100%;height:auto;"></a>'
                f'<figcaption><strong>{_esc(title)}</strong> &mdash; {_esc(metrics)}</figcaption>'
                f"</figure>"
            )

    (gallery_dir / "index.html").write_text(
        _page_shell("HL-20 Appendix F Overlays — Rumoca 6-DoF", "../style.css", "\n".join(body)),
        encoding="utf-8",
    )
    return count
