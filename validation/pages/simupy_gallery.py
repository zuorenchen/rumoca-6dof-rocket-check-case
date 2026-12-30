"""Per-case SimuPy-Flight-style comparison plot HTML gallery builder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from validation.pages.html_utils import _esc, _fmt, _fmt_rtf, _page_shell, _render_table


def _build_simupy_pages(
    out_dir: Path,
    simupy_manifest: list[dict[str, Any]],
    nesc: dict[str, Any] | None,
    has_plot_fn: Any,
) -> list[str]:
    simupy_dir = out_dir / "simupy"
    simupy_dir.mkdir(parents=True, exist_ok=True)

    passive_map = {r["case_id"]: r for r in (nesc or {}).get("passive", [])}
    orbital_map = {r["case_id"]: r for r in (nesc or {}).get("orbital", [])}
    c17_data = (nesc or {}).get("case17")
    case_ids = [e["case_id"] for e in simupy_manifest]

    # Build simupy/index.html
    index_rows: list[list[tuple[str, bool]]] = []
    for e in simupy_manifest:
        cid = e["case_id"]
        n_plots = len(e["groups"]) * 2
        if cid in passive_map:
            r = passive_map[cid]
            desc = _esc(r.get("description", ""))
            pos = f'{_fmt(r.get("final_pos_err_ft"), ".3f")} ft'
            att = f'{_fmt(r.get("max_euler_err_deg"), ".4f")}°'
            ms = _fmt(r.get("solve_ms"), ".1f")
            rtf = _fmt_rtf(r.get("solve_rtf"))
        elif cid == "Atmos_17" and c17_data:
            desc = "Two-stage rocket to orbit (200 s)"
            pos = f'{_fmt(c17_data["final_pos_err_ft"].get("py"), ".3f")} ft'
            att = f'{_fmt(c17_data["col_report"].get("eulerAngle_deg_Pitch", {}).get("py_max"), ".4f")}°'
            ms = _fmt(c17_data.get("solve_ms_py"), ".1f")
            rtf = _fmt_rtf(c17_data.get("solve_rtf_py"))
        elif cid in orbital_map:
            r = orbital_map[cid]
            desc = _esc(r.get("description", ""))
            pos = f'{_fmt(r.get("final_eci_err_m"), ".3f")} m'
            att = f'{_fmt(r.get("max_eul_err_deg"), ".4f")}°'
            ms = _fmt(r.get("solve_ms"), ".1f")
            rtf = _fmt_rtf(r.get("solve_rtf"))
        else:
            desc, pos, att, ms, rtf = "", "—", "—", "—", "—"

        index_rows.append([
            (f'<a href="{_esc(cid)}.html"><code>{_esc(cid)}</code></a>', False),
            (desc, False),
            (pos, True),
            (att, True),
            (ms, True),
            (rtf, True),
            (str(n_plots), True),
        ])

    idx_body = [
        '<p class="meta"><a href="../index.html">&larr; Back to Main Report</a></p>',
        "<h1>SimuPy-Flight-Style NESC Comparison Plots</h1>",
        (
            '<p class="note">Generated with NASA&#39;s unmodified '
            '<code>third_party/simupy_flight/nesc_testcase_helper.py</code> '
            '(<a href="https://github.com/nasa/simupy-flight">nasa/simupy-flight</a>, NOSA-1.3), matching the '
            '<a href="https://nasa.github.io/simupy-flight/nesc_test_cases/index.html">SimuPy-Flight NESC gallery</a>.</p>'
        ),
        _render_table(
            [
                ("Case", False),
                ("Description", False),
                ("Final Pos Diff", True),
                ("Max Euler Diff", True),
                ("Solve [ms]", True),
                ("RTF", True),
                ("Plots", True),
            ],
            index_rows,
        ),
    ]
    (simupy_dir / "index.html").write_text(
        _page_shell("SimuPy-Flight-Style NESC Plots — Rumoca 6-DoF", "../style.css", "\n".join(idx_body)),
        encoding="utf-8",
    )

    # Build simupy/<CaseID>.html
    for idx, e in enumerate(simupy_manifest):
        cid = e["case_id"]
        prev_link = f'<a href="{_esc(case_ids[idx - 1])}.html">&larr; {_esc(case_ids[idx - 1])}</a>' if idx > 0 else "—"
        next_link = f'<a href="{_esc(case_ids[idx + 1])}.html">{_esc(case_ids[idx + 1])} &rarr;</a>' if idx + 1 < len(case_ids) else "—"
        baselines = ", ".join(e.get("labels", []))
        skipped = e.get("skipped", [])
        skip_note = f' &middot; Skipped corrupted archive: <code>{_esc(", ".join(skipped))}</code>' if skipped else ""

        parts = [
            f'<p class="meta"><a href="../index.html">&larr; Main Report</a> | <a href="index.html">All {len(case_ids)} Cases</a> | {prev_link} | {next_link}</p>',
            f"<h1>{_esc(cid)}</h1>",
            f'<p class="note">Baselines plotted: <code>{_esc(baselines)}</code>{skip_note}</p>',
        ]

        if cid in passive_map:
            r = passive_map[cid]
            parts.append(f'<p>{_esc(r.get("description", ""))}</p>')
            parts.append(
                _render_table(
                    [
                        ("vs SIM 04 Final Δr [ft]", True),
                        ("Max Δr [ft]", True),
                        ("Max Vel [ft/s]", True),
                        ("Max Alt [ft]", True),
                        ("Ens. Best / Med [ft]", True),
                        ("Max Euler [deg]", True),
                        ("Max Rate [deg/s]", True),
                        ("Solve [ms]", True),
                        ("RTF", True),
                    ],
                    [[
                        (_fmt(r.get("final_pos_err_ft"), ".3f"), True),
                        (_fmt(r.get("max_pos_err_ft"), ".3f"), True),
                        (_fmt(r.get("max_vel_err_fps"), ".4f"), True),
                        (_fmt(r.get("max_alt_err_ft"), ".3f"), True),
                        (f'{_fmt(r.get("ensemble_best_ft"), ".3f")} / {_fmt(r.get("ensemble_median_ft"), ".3f")}', True),
                        (_fmt(r.get("max_euler_err_deg"), ".4f"), True),
                        (_fmt(r.get("max_rate_err_deg_s"), ".4f"), True),
                        (_fmt(r.get("solve_ms"), ".1f"), True),
                        (_fmt_rtf(r.get("solve_rtf")), True),
                    ]],
                )
            )
        elif cid == "Atmos_17" and c17_data:
            parts.append("<p>Two-stage rocket to orbit (<code>t = 200 s</code>, vs SIM 04).</p>")
            parts.append(
                _render_table(
                    [
                        ("Py Final Δr [ft]", True),
                        ("C99 Final Δr [ft]", True),
                        ("SIM 05 Final Δr [ft]", True),
                        ("Py Max Vel [ft/s]", True),
                        ("Py Solve [ms]", True),
                        ("Py RTF", True),
                    ],
                    [[
                        (_fmt(c17_data["final_pos_err_ft"].get("py"), ".4f"), True),
                        (_fmt(c17_data["final_pos_err_ft"].get("c"), ".4f"), True),
                        (_fmt(c17_data["final_pos_err_ft"].get("sim05"), ".4f"), True),
                        (_fmt(c17_data["max_vel_err_fps"].get("py"), ".4f"), True),
                        (_fmt(c17_data.get("solve_ms_py"), ".1f"), True),
                        (_fmt_rtf(c17_data.get("solve_rtf_py")), True),
                    ]],
                )
            )
        elif cid in orbital_map:
            r = orbital_map[cid]
            parts.append(f'<p>{_esc(r.get("description", ""))}</p>')
            rho_str = "fixed ρ" if cid == "Orbit_06A" else _fmt(r.get("med_rho_rel_pct"), ".2f", "%")
            parts.append(
                _render_table(
                    [
                        ("Final ECI [m]", True),
                        ("Max ECI [m]", True),
                        ("Max Vel [m/s]", True),
                        ("Max ECEF [m]", True),
                        ("Max LVLH Euler [deg]", True),
                        ("Max Rate [deg/s]", True),
                        ("Med ρ Err", True),
                        ("Solve [ms]", True),
                        ("RTF", True),
                    ],
                    [[
                        (_fmt(r.get("final_eci_err_m"), ".3f"), True),
                        (_fmt(r.get("max_eci_err_m"), ".3f"), True),
                        (_fmt(r.get("max_vel_err_mps"), ".4f"), True),
                        (_fmt(r.get("max_ecef_err_m"), ".3f"), True),
                        (_fmt(r.get("max_eul_err_deg"), ".4f"), True),
                        (_fmt(r.get("max_rate_err_deg_s"), ".5f"), True),
                        (rho_str, True),
                        (_fmt(r.get("solve_ms"), ".1f"), True),
                        (_fmt_rtf(r.get("solve_rtf")), True),
                    ]],
                )
            )

        gallery_rows: list[list[tuple[str, bool]]] = []
        for g in e.get("groups", []):
            abs_rel = f"plots/simupy_style/{g['abs_file']}"
            del_rel = f"plots/simupy_style/{g['delta_file']}"
            abs_cell = (
                f'<a href="../{_esc(abs_rel)}"><img src="../{_esc(abs_rel)}" alt="{_esc(cid)} {_esc(g["title"])}" loading="lazy"></a>'
                if has_plot_fn(abs_rel)
                else "—"
            )
            del_cell = (
                f'<a href="../{_esc(del_rel)}"><img src="../{_esc(del_rel)}" alt="{_esc(cid)} {_esc(g["title"])} delta" loading="lazy"></a>'
                if has_plot_fn(del_rel)
                else "—"
            )
            gallery_rows.append([
                (_esc(g["title"]), False),
                (abs_cell, False),
                (del_cell, False),
            ])
        parts.append(
            _render_table(
                [("Quantity", False), ("Value vs NESC", False), ("Δ vs NESC Ensemble Avg", False)],
                gallery_rows,
                table_class="gallery",
            )
        )

        (simupy_dir / f"{cid}.html").write_text(
            _page_shell(f"{cid} — SimuPy-Flight-Style Plots", "../style.css", "\n".join(parts)),
            encoding="utf-8",
        )

    return case_ids
