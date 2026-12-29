#!/usr/bin/env python3
"""Build a minimal Markdown-style static HTML validation site from live CI simulation outputs."""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO_URL = "https://github.com/zuorenchen/rumoca-6dof-rocket-check-case"

STYLE_CSS = """\
:root { color-scheme: light; }
* { box-sizing: border-box; }
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans", Helvetica, Arial, sans-serif;
  font-size: 14px;
  line-height: 1.5;
  color: #1f2328;
  background: #ffffff;
  max-width: 1120px;
  margin: 0 auto;
  padding: 24px 20px 48px;
}
h1, h2, h3 {
  font-weight: 600;
  line-height: 1.25;
  margin: 1.3em 0 0.55em;
}
h1 { font-size: 1.7em; margin-top: 0; padding-bottom: 0.3em; border-bottom: 1px solid #d0d7de; }
h2 { font-size: 1.3em; padding-bottom: 0.25em; border-bottom: 1px solid #d0d7de; }
h3 { font-size: 1.05em; }
p, ul { margin: 0.45em 0 0.8em; }
ul { padding-left: 1.5em; }
a { color: #0969da; text-decoration: none; }
a:hover { text-decoration: underline; }
code {
  font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
  font-size: 88%;
  background: #f6f8fa;
  padding: 0.12em 0.32em;
  border-radius: 4px;
}
hr { border: 0; border-top: 1px solid #d0d7de; margin: 1.6em 0; }
.meta { color: #656d76; font-size: 13px; margin: 0.3em 0 0.9em; }
.note { color: #57606a; font-size: 12.5px; margin: 0.4em 0 0.8em; }
.toc { font-size: 13px; margin: 0.6em 0 1.2em; }
.table-wrap { overflow-x: auto; margin: 0.6em 0 1em; }
table { border-collapse: collapse; width: max-content; min-width: 100%; font-size: 12.5px; }
th, td {
  border: 1px solid #d0d7de;
  padding: 5px 8px;
  text-align: left;
  vertical-align: top;
  white-space: nowrap;
}
th { background: #f6f8fa; font-weight: 600; }
tbody tr:nth-child(even) { background: #f6f8fa; }
th.num, td.num { text-align: right; font-variant-numeric: tabular-nums; }
td.wrap, th.wrap { white-space: normal; }
figure { margin: 0.7em 0 1.1em; }
figure img, td img {
  display: block;
  max-width: 100%;
  height: auto;
  border: 1px solid #d0d7de;
  background: #fff;
}
figcaption { color: #57606a; font-size: 12px; margin-top: 4px; }
table.gallery { width: 100%; table-layout: fixed; }
table.gallery th:first-child, table.gallery td:first-child { width: 18%; white-space: normal; }
table.gallery td { vertical-align: middle; }
table.gallery img { width: 100%; }
"""

CASE17_DISPLAY_COLS: tuple[tuple[str, str], ...] = (
    ("altitudeMsl_ft", "altitudeMsl_ft [ft]"),
    ("longitude_deg", "longitude_deg [deg]"),
    ("eiVelocity_3d_ft_s", "eiVelocity_3d [ft/s]"),
    ("eulerAngle_deg_Pitch", "eulerAngle_deg_Pitch [deg]"),
    ("bodyAngularRateWrtEi_deg_s_Pitch", "bodyAngularRate_Pitch [deg/s]"),
    ("localGravity_ft_s2", "localGravity [ft/s²]"),
    ("airDensity_slug_ft3", "airDensity [slug/ft³]"),
    ("mach", "mach"),
    ("dynamicPressure_lbf_ft2", "dynamicPressure [lbf/ft²]"),
    ("aero_bodyForce_lbf_X", "aero_bodyForce_X [lbf]"),
    ("aero_bodyForce_lbf_Z", "aero_bodyForce_Z [lbf]"),
    ("aero_bodyMoment_ftlbf_M", "aero_bodyMoment_M [ft·lbf]"),
)


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _fmt(val: Any, spec: str = ".2f", suffix: str = "", signed: bool = False) -> str:
    if val is None or not isinstance(val, (int, float)):
        return "—"
    if isinstance(val, float) and not math.isfinite(val):
        return "—"
    fmt_spec = f"+{spec}" if signed else spec
    return f"{format(val, fmt_spec)}{suffix}"


def _fmt_rtf(val: Any) -> str:
    if val is None or not isinstance(val, (int, float)):
        return "—"
    if val >= 1000.0:
        return f"{val:,.0f}×"
    if val >= 10.0:
        return f"{val:.1f}×"
    return f"{val:.1f}×"


def _fmt_ms_auto(val: Any) -> str:
    if val is None or not isinstance(val, (int, float)):
        return "—"
    if val >= 1000.0:
        return f"{val / 1000.0:.2f} s"
    return f"{val:.1f} ms"


def _load_json(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_junit(path: Path) -> dict[str, int] | None:
    if not path.exists():
        return None
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
    tests = sum(int(s.attrib.get("tests", 0)) for s in suites)
    failures = sum(int(s.attrib.get("failures", 0)) for s in suites)
    errors = sum(int(s.attrib.get("errors", 0)) for s in suites)
    skipped = sum(int(s.attrib.get("skipped", 0)) for s in suites)
    passed = tests - failures - errors - skipped
    return {"tests": tests, "passed": passed, "failures": failures, "errors": errors, "skipped": skipped}


def _resolve_git_sha() -> str:
    env_sha = os.environ.get("GITHUB_SHA", "").strip()
    if env_sha:
        return env_sha
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _render_table(headers: list[tuple[str, bool]], rows: list[list[tuple[str, bool]]], table_class: str = "") -> str:
    cls_attr = f' class="{table_class}"' if table_class else ""
    thead = "".join(f'<th{" class=\"num\"" if is_num else ""}>{label}</th>' for label, is_num in headers)
    tbody_rows = []
    for row in rows:
        cells = "".join(f'<td{" class=\"num\"" if is_num else ""}>{content}</td>' for content, is_num in row)
        tbody_rows.append(f"<tr>{cells}</tr>")
    return f'<div class="table-wrap"><table{cls_attr}><thead><tr>{thead}</tr></thead><tbody>{"".join(tbody_rows)}</tbody></table></div>'


def _figure(src: str, alt: str, caption: str) -> str:
    return (
        f'<figure><a href="{_esc(src)}">'
        f'<img src="{_esc(src)}" alt="{_esc(alt)}" loading="lazy"></a>'
        f"<figcaption>{caption}</figcaption></figure>"
    )


def _page_shell(title: str, css_href: str, body_html: str) -> str:
    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"  <title>{_esc(title)}</title>\n"
        f'  <link rel="stylesheet" href="{_esc(css_href)}">\n'
        "</head>\n"
        "<body>\n"
        f"{body_html}\n"
        "</body>\n"
        "</html>\n"
    )


def _copy_plots(results_dir: Path, out_dir: Path) -> None:
    src_plots = results_dir / "plots"
    dst_plots = out_dir / "plots"
    if dst_plots.exists():
        shutil.rmtree(dst_plots)
    if not src_plots.exists():
        dst_plots.mkdir(parents=True, exist_ok=True)
        return
    for root, _, files in os.walk(src_plots):
        rel_root = Path(root).relative_to(src_plots)
        for fname in files:
            if Path(fname).suffix.lower() not in {".png", ".svg", ".jpg", ".jpeg", ".webp"}:
                continue
            src_file = Path(root) / fname
            dst_file = dst_plots / rel_root / fname
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)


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


def build_site(
    output_dir: Path,
    results_dir: Path,
    build_dir: Path,
    repo_url: str = DEFAULT_REPO_URL,
) -> Path:
    """Assemble the complete static validation website inside `output_dir`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / ".nojekyll").write_text("", encoding="utf-8")
    (output_dir / "style.css").write_text(STYLE_CSS, encoding="utf-8")
    _copy_plots(results_dir, output_dir)

    def has_plot(rel_path: str) -> bool:
        return (output_dir / rel_path).exists()

    nesc = _load_json(results_dir / "nesc_metrics.json")
    bench = _load_json(results_dir / "benchmark_metrics.json")
    ato = _load_json(results_dir / "ascent_to_orbit_metrics.json")
    rpy = _load_json(results_dir / "rocketpy_metrics.json")
    rpy_mc = _load_json(results_dir / "rocketpy_mc_metrics.json")
    plants = _load_json(build_dir / "plants_manifest.json")
    junit = _parse_junit(results_dir / "junit.xml")
    simupy_raw = _load_json(results_dir / "plots" / "simupy_style" / "manifest.json")
    simupy_manifest = simupy_raw if isinstance(simupy_raw, list) else []

    case_ids = _build_simupy_pages(output_dir, simupy_manifest, nesc if isinstance(nesc, dict) else None, has_plot) if simupy_manifest else []
    simupy_set = set(case_ids)

    def case_link(cid: str) -> str:
        if cid in simupy_set:
            return f'<a href="simupy/{_esc(cid)}.html"><code>{_esc(cid)}</code></a>'
        return f"<code>{_esc(cid)}</code>"

    sha = _resolve_git_sha()
    short_sha = sha[:7] if sha else ""
    now_utc = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    meta_parts: list[str] = []
    if short_sha:
        meta_parts.append(f'Commit <a href="{_esc(repo_url)}/commit/{_esc(sha)}"><code>{_esc(short_sha)}</code></a>')
    meta_parts.append(f"Built {now_utc}")
    run_id = os.environ.get("GITHUB_RUN_ID", "").strip()
    if run_id:
        meta_parts.append(f'<a href="{_esc(repo_url)}/actions/runs/{_esc(run_id)}">CI run</a>')
    if junit is not None:
        meta_parts.append(f"pytest {junit['passed']}/{junit['tests']} passed")
    if isinstance(plants, dict) and plants.get("rumoca_version"):
        meta_parts.append(f"rumoca {html.escape(str(plants['rumoca_version']))}")
    if isinstance(rpy, dict) and rpy.get("rocketpy_version"):
        meta_parts.append(f"rocketpy {html.escape(str(rpy['rocketpy_version']))}")
    meta_parts.append(f'<a href="{_esc(repo_url)}">GitHub</a>')
    meta_parts.append(f'<a href="{_esc(repo_url)}/blob/main/docs/nesc_errata.md">NESC Errata (16)</a>')

    body: list[str] = [
        "<h1>Rumoca 6-DoF Simulator — Validation &amp; Benchmarks</h1>",
        f'<p class="meta">{" &middot; ".join(meta_parts)}</p>',
        (
            '<p class="toc">'
            '<a href="#nesc-passive">NESC Atmos 01–10</a> &middot; '
            '<a href="#nesc-case17">NESC Case 17</a> &middot; '
            '<a href="#nesc-orbital">NESC Orbital 02–11</a> &middot; '
            '<a href="#simupy-plots">SimuPy-Style Plots</a> &middot; '
            '<a href="#runtimes">Run Times &amp; Benchmarks</a> &middot; '
            '<a href="#rocketpy">RocketPy Real Flights</a> &middot; '
            '<a href="#ascent-to-orbit">Ascent-to-Orbit</a> &middot; '
            '<a href="#models">Models &amp; Codegen</a>'
            "</p>"
        ),
    ]

    # Section 1: NESC Passive Atmospheric
    body.append('<h2 id="nesc-passive">1. NESC Passive Atmospheric (Atmos 01–10, t = 30 s)</h2>')
    if isinstance(nesc, dict) and nesc.get("passive"):
        rows = []
        for r in nesc["passive"]:
            rows.append([
                (case_link(r["case_id"]), False),
                (_esc(r.get("description", "")), False),
                (_fmt(r.get("final_pos_err_ft"), ".3f"), True),
                (_fmt(r.get("max_pos_err_ft"), ".3f"), True),
                (_fmt(r.get("max_vel_err_fps"), ".4f"), True),
                (_fmt(r.get("max_alt_err_ft"), ".3f"), True),
                (f'{_fmt(r.get("ensemble_best_ft"), ".3f")} / {_fmt(r.get("ensemble_median_ft"), ".3f")}', True),
                (_fmt(r.get("max_euler_err_deg"), ".4f"), True),
                (_fmt(r.get("max_rate_err_deg_s"), ".4f"), True),
                (_fmt(r.get("solve_ms"), ".1f"), True),
                (_fmt_rtf(r.get("solve_rtf")), True),
            ])
        body.append(
            _render_table(
                [
                    ("Case", False),
                    ("Description", False),
                    ("SIM 04 Final Δr [ft]", True),
                    ("Max Δr [ft]", True),
                    ("Max Vel [ft/s]", True),
                    ("Max Alt [ft]", True),
                    ("Ens. Best / Med [ft]", True),
                    ("Max Euler [deg]", True),
                    ("Max Rate [deg/s]", True),
                    ("Solve [ms]", True),
                    ("RTF", True),
                ],
                rows,
            )
        )
    else:
        body.append('<p class="note">No NESC passive metrics found.</p>')
    if has_plot("plots/passive_cases_validation.png"):
        body.append(_figure("plots/passive_cases_validation.png", "Passive cases validation", "Passive 13-state stepping-stone cases vs NASA NESC ensemble."))

    # Section 2: NESC Case 17
    body.append('<h2 id="nesc-case17">2. NESC Atmospheric Case 17 (Two-Stage Rocket, t = 200 s)</h2>')
    if isinstance(nesc, dict) and nesc.get("case17"):
        c17 = nesc["case17"]
        phases = c17.get("phases", {})
        pkeys = [
            "S1_burn [0, 37.38s]",
            "Coast [37.38, 134.17s]",
            "S2_burn [134.17, 195.36s]",
            "Orbit [195.36, 200s]",
        ]
        c99 = bench.get("c99", {}) if isinstance(bench, dict) else {}
        fin = c17.get("final_pos_err_ft", {})
        mvel = c17.get("max_vel_err_fps", {})
        rows17 = [
            [
                ("<strong>Rumoca (Py DOP853)</strong>", False),
                *[(_fmt(phases.get(k, {}).get("py_max_ft"), ".3f"), True) for k in pkeys],
                (f'<strong>{_fmt(fin.get("py"), ".4f")}</strong>', True),
                (_fmt(mvel.get("py"), ".4f"), True),
                (_fmt(c17.get("solve_ms_py"), ".1f"), True),
                (_fmt_rtf(c17.get("solve_rtf_py")), True),
            ],
            [
                ("<strong>Rumoca (C99 RK4, dt=2 ms)</strong>", False),
                *[(_fmt(phases.get(k, {}).get("c_max_ft"), ".3f"), True) for k in pkeys],
                (f'<strong>{_fmt(fin.get("c"), ".4f")}</strong>', True),
                (_fmt(mvel.get("c"), ".4f"), True),
                (_fmt(c99.get("flight_ms"), ".1f"), True),
                (_fmt_rtf(c99.get("flight_rtf")), True),
            ],
            [
                ("NESC SIM 05 (1 kHz ref)", False),
                *[(_fmt(phases.get(k, {}).get("05_max_ft"), ".3f"), True) for k in pkeys],
                (_fmt(fin.get("sim05"), ".4f"), True),
                (_fmt(mvel.get("sim05"), ".4f"), True),
                ("—", True),
                ("—", True),
            ],
            [
                ("Rumoca Py vs C99", False),
                ("—", True),
                ("—", True),
                ("—", True),
                ("—", True),
                (_fmt(fin.get("py_vs_c"), ".4f"), True),
                ("—", True),
                ("—", True),
                ("—", True),
            ],
        ]
        body.append("<h3>Phase-wise &amp; Final 3D ECI Error vs SIM 04</h3>")
        body.append(
            _render_table(
                [
                    ("Run", False),
                    ("S1 Burn [ft]", True),
                    ("Coast [ft]", True),
                    ("S2 Burn [ft]", True),
                    ("Orbit [ft]", True),
                    ("Final Pos [ft]", True),
                    ("Max Vel [ft/s]", True),
                    ("Solve [ms]", True),
                    ("RTF", True),
                ],
                rows17,
            )
        )

        ev_ref = c17.get("events_sim04_ref") or {}
        ev_py = c17.get("events_py") or {}
        ev_c = c99.get("events") or {}
        body.append("<h3>Discrete Event Timing (Zero-Delay Root Finding)</h3>")
        body.append(
            _render_table(
                [("Event", False), ("SIM 04 [s]", True), ("Rumoca Py [s]", True), ("Rumoca C99 [s]", True)],
                [
                    [("Stage 1 burnout (<code>t_bo1</code>)", False), (_fmt(ev_ref.get("t_bo1"), ".6f"), True), (_fmt(ev_py.get("t_bo1"), ".9f"), True), (_fmt(ev_c.get("t_bo1"), ".9f"), True)],
                    [("Stage separation (<code>t_stage</code>)", False), (_fmt(ev_ref.get("t_stage"), ".6f"), True), (_fmt(ev_py.get("t_stage"), ".9f"), True), (_fmt(ev_c.get("t_stage"), ".9f"), True)],
                    [("Stage 2 burnout (<code>t_bo2</code>)", False), (_fmt(ev_ref.get("t_bo2"), ".6f"), True), (_fmt(ev_py.get("t_bo2"), ".9f"), True), (_fmt(ev_c.get("t_bo2"), ".9f"), True)],
                ],
            )
        )

        col_rep = c17.get("col_report", {})
        col_rows = []
        for key, label in CASE17_DISPLAY_COLS:
            if key not in col_rep:
                continue
            d = col_rep[key]
            spec = ".4e" if key in {"airDensity_slug_ft3", "longitude_deg", "localGravity_ft_s2", "bodyAngularRateWrtEi_deg_s_Pitch"} else ".4f"
            col_rows.append([
                (f"<code>{_esc(label)}</code>", False),
                (_fmt(d.get("py_max"), spec), True),
                (_fmt(d.get("c_max"), spec), True),
                (_fmt(d.get("sim05_max"), spec), True),
            ])
        body.append("<h3>Key Channel Max |Error| vs SIM 04</h3>")
        body.append(
            _render_table(
                [("Channel", False), ("Rumoca (Py)", True), ("Rumoca (C99)", True), ("NESC SIM 05", True)],
                col_rows,
            )
        )
    if "Atmos_17" in simupy_set:
        body.append('<p class="note">Per-channel SimuPy-Flight-style plots: <a href="simupy/Atmos_17.html"><code>simupy/Atmos_17.html</code></a></p>')
    if has_plot("plots/case17_overview.png"):
        body.append(_figure("plots/case17_overview.png", "Case 17 overview", "Case 17 trajectory &amp; loads vs SIM 04/05/06."))
    if has_plot("plots/case17_residuals_vs_sim04.png"):
        body.append(_figure("plots/case17_residuals_vs_sim04.png", "Case 17 residuals", "Case 17 residuals relative to SIM 04 (22 ft target band = SIM 05 spread)."))

    # Section 3: NESC Orbital
    body.append('<h2 id="nesc-orbital">3. NESC Orbital Check-Cases (All 26 Scenarios, 8 h vs SIM B)</h2>')
    if isinstance(nesc, dict) and nesc.get("orbital"):
        orb_rows = []
        omap: dict[str, dict[str, Any]] = {}
        skipped_notes: list[str] = []
        for r in nesc["orbital"]:
            cid = r["case_id"]
            omap[cid] = r
            rho_str = "fixed ρ" if cid == "Orbit_06A" else _fmt(r.get("med_rho_rel_pct"), ".2f", "%")
            if r.get("skipped"):
                skipped_notes.append(f"{cid}: {', '.join(r['skipped'])}")
            orb_rows.append([
                (case_link(cid), False),
                (_esc(r.get("description", "")), False),
                (_fmt(r.get("final_eci_err_m"), ".3f"), True),
                (_fmt(r.get("max_eci_err_m"), ".3f"), True),
                (_fmt(r.get("max_vel_err_mps"), ".4f"), True),
                (_fmt(r.get("max_ecef_err_m"), ".3f"), True),
                (_fmt(r.get("max_eul_err_deg"), ".4f"), True),
                (_fmt(r.get("max_rate_err_deg_s"), ".5f"), True),
                (rho_str, True),
                (_fmt(r.get("solve_ms"), ".1f"), True),
                (_fmt_rtf(r.get("solve_rtf")), True),
            ])
        body.append(
            _render_table(
                [
                    ("Case", False),
                    ("Description", False),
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
                orb_rows,
            )
        )
        notes = []
        c06c = omap.get("Orbit_06C", {}).get("sim_c_final_eci_err_m")
        c06d = omap.get("Orbit_06D", {}).get("sim_c_final_eci_err_m")
        if c06c is not None or c06d is not None:
            notes.append(
                f"Pulse vs SIM C: <code>Orbit_06C</code> {_fmt(c06c, '.4f')} m, "
                f"<code>Orbit_06D</code> {_fmt(c06d, '.4f')} m (SIM B fixed-step lag across pulse edges)."
            )
        notes.append("<code>Orbit_06A</code> uses fixed ρ = 1.4e-12 kg/m³ in EOM while SIM B logs dynamic MET density.")
        if skipped_notes:
            notes.append(f"Skipped corrupted NASA archive(s): <code>{_esc('; '.join(skipped_notes))}</code>.")
        body.append(f'<p class="note">{" ".join(notes)}</p>')
    if has_plot("plots/orbital_cases_validation.png"):
        body.append(_figure("plots/orbital_cases_validation.png", "Orbital cases validation", "Orbital 13-state check-cases vs SIM B (gravity, MET density, drag/escape, LVLH pitch)."))

    # Section 4: SimuPy-Flight-Style Plots
    body.append('<h2 id="simupy-plots">4. SimuPy-Flight-Style Comparison Plots</h2>')
    if case_ids:
        atmos_ids = [c for c in case_ids if c.startswith("Atmos_")]
        orb_ids = [c for c in case_ids if c.startswith("Orbit_")]
        total_pngs = sum(len(e.get("groups", [])) * 2 for e in simupy_manifest)
        body.append(
            f'<p class="note"><a href="simupy/index.html"><strong>Open full gallery index ({len(case_ids)} cases, {total_pngs} plots)</strong></a> '
            "&middot; Generated with unmodified NASA <code>nesc_testcase_helper.py</code> (NOSA-1.3).</p>"
        )
        if atmos_ids:
            links = " &middot; ".join(f'<a href="simupy/{_esc(c)}.html"><code>{_esc(c)}</code></a>' for c in atmos_ids)
            body.append(f"<p><strong>Atmospheric ({len(atmos_ids)}):</strong> {links}</p>")
        if orb_ids:
            links = " &middot; ".join(f'<a href="simupy/{_esc(c)}.html"><code>{_esc(c)}</code></a>' for c in orb_ids)
            body.append(f"<p><strong>Orbital ({len(orb_ids)}):</strong> {links}</p>")
    else:
        body.append('<p class="note">No SimuPy-style plot manifest found.</p>')

    # Section 5: Run Times & Benchmarks
    body.append('<h2 id="runtimes">5. NESC Run Times &amp; HIL / JAX Benchmarks</h2>')
    if isinstance(nesc, dict) and nesc.get("runtime_summary"):
        rs = nesc["runtime_summary"]
        o_min = _fmt_rtf(rs.get("orbital_min_rtf"))
        o_max = _fmt_rtf(rs.get("orbital_max_rtf"))
        c99 = bench.get("c99", {}) if isinstance(bench, dict) else {}
        p_rows = nesc.get("passive", [])
        p_rtfs = [r["solve_rtf"] for r in p_rows if isinstance(r.get("solve_rtf"), (int, float))]
        p_range = f"{_fmt_rtf(min(p_rtfs))} – {_fmt_rtf(max(p_rtfs))}" if p_rtfs else "—"
        suite_rows = [
            [("Atmos 01–10 (Py DOP853)", False), ("10", True), ("30 s", True), (_fmt_ms_auto(rs.get("atmos_passive_total_ms")), True), (_fmt_ms_auto(rs.get("atmos_passive_med_ms")), True), (p_range, True)],
            [("Atmos 17 (Py DOP853)", False), ("1", True), ("200 s", True), (_fmt_ms_auto(rs.get("atmos_17_py_ms")), True), (_fmt_ms_auto(rs.get("atmos_17_py_ms")), True), (_fmt_rtf((nesc.get("case17") or {}).get("solve_rtf_py")), True)],
            [("Atmos 17 (C99 RK4, dt=2 ms)", False), ("1", True), ("200 s", True), (_fmt_ms_auto(c99.get("flight_ms")), True), (_fmt_ms_auto(c99.get("flight_ms")), True), (_fmt_rtf(c99.get("flight_rtf")), True)],
            [("Orbit 02–11 (Py DOP853)", False), (str(len(nesc.get("orbital", []))), True), ("28,800 s (8 h)", True), (_fmt_ms_auto(rs.get("orbital_total_ms")), True), (_fmt_ms_auto(rs.get("orbital_med_ms")), True), (f"{o_min} – {o_max}", True)],
            [("<strong>All 37 NESC Cases (Py DOP853)</strong>", False), ("<strong>37</strong>", True), ("—", True), (f'<strong>{_fmt_ms_auto(rs.get("all_37_total_ms"))}</strong>', True), ("—", True), ("—", True)],
        ]
        body.append("<h3>NESC Suite Solve Times</h3>")
        body.append(
            _render_table(
                [("Suite", False), ("Cases", True), ("Horizon", True), ("Total Solve", True), ("Median / Case", True), ("RTF Range", True)],
                suite_rows,
            )
        )

    if isinstance(bench, dict):
        c99 = bench.get("c99", {})
        jx = bench.get("jax", {})
        bench_rows = [
            [("Pure C99 single RHS (<code>-O3</code>, 14-state)", False), (f'{_fmt(c99.get("rhs_ns"), ".1f")} ns / call', True), (f'{_fmt(c99.get("rhs_mcalls_s"), ".2f")}M calls/s', True)],
            [(f'Pure C99 200 s Case 17 (<code>dt=2 ms</code>, {c99.get("c_runs") or "—"} runs, no I/O)', False), (f'{_fmt(c99.get("flight_ms"), ".2f")} ms / flight', True), (_fmt_rtf(c99.get("flight_rtf")), True)],
        ]
        if jx.get("error"):
            bench_rows.append([("JAX CPU <code>vmap+jit</code>", False), ("error", True), (_esc(jx["error"]), False)])
        else:
            bench_rows.append([
                (f'JAX CPU <code>vmap+jit</code> (batch={jx.get("batch_size")}, steps={jx.get("n_steps")}, dt=10 ms)', False),
                (f'{_fmt(jx.get("wall_ms"), ".2f")} ms', True),
                (f'{_fmt(jx.get("env_steps_per_s"), ".3e")} steps/s ({_fmt_rtf(jx.get("agg_rtf"))})', True),
            ])
        body.append("<h3>HIL (C99) &amp; Batched ML/RL (JAX) Benchmarks</h3>")
        body.append(_render_table([("Workload", False), ("Latency / Runtime", True), ("Throughput / RTF", True)], bench_rows))
    if isinstance(rpy, dict) and any(f.get("rp_solve_time_ms") is not None for f in rpy.get("flights", [])):
        body.append('<p class="note">See <a href="#rocketpy-runtime">Section 6</a> for RocketPy vs Rumoca ascent-only and Calisto Monte Carlo CPU runtime comparisons.</p>')

    # Section 6: RocketPy Real Flights
    body.append('<h2 id="rocketpy">6. RocketPy Real-Flight Ascent Validation</h2>')
    if isinstance(rpy, dict) and rpy.get("flights"):
        t1_rows = []
        t2_rows = []
        for f in rpy["flights"]:
            t1_rows.append([
                (_esc(f["name"]), False),
                (_fmt(f.get("apogee_sim_m"), ".1f"), True),
                (_fmt(f.get("apogee_meas_m"), ".1f"), True),
                (_fmt(f.get("apogee_abs_err_m"), ".1f", signed=True), True),
                (_fmt(f.get("apogee_rel_err_pct"), ".2f", "%", signed=True), True),
                (f'{_fmt(f.get("t_apo_sim_s"), ".2f")} / {_fmt(f.get("t_apo_meas_s"), ".2f")}', True),
                (_fmt(f.get("t_apo_err_s"), ".2f", signed=True), True),
                (_fmt(f.get("alt_rmse_m"), ".1f"), True),
                (_fmt(f.get("solve_time_ms"), ".1f"), True),
                (_fmt_rtf(f.get("rtf")), True),
            ])
            gnss_s = "—" if f.get("gnss_horiz_rmse_m") is None else f'{_fmt(f.get("gnss_horiz_rmse_m"), ".1f")} / {_fmt(f.get("gnss_apo_err_m"), ".1f")}'
            az_rmse_s = "—" if f.get("az_rmse") is None else f'{_fmt(f.get("az_rmse"), ".1f")} / {_fmt(f.get("az_coast_rmse"), ".1f")}'
            t2_rows.append([
                (_esc(f["name"]), False),
                (f'{_fmt(f.get("vz_max_sim"), ".1f")} / {_fmt(f.get("vz_max_meas"), ".1f")}', True),
                (_fmt(f.get("vz_rmse"), ".1f"), True),
                (f'{_fmt(f.get("az_max_sim"), ".1f")} / {_fmt(f.get("az_max_meas"), ".1f")}', True),
                (az_rmse_s, True),
                (gnss_s, True),
                (f'{_fmt(f.get("out_of_rail_time_s"), ".2f")} / {_fmt(f.get("out_of_rail_vel_m_s"), ".1f")}', True),
                (_fmt(f.get("max_mach"), ".2f"), True),
                ("Yes (<code>F_aero_ext_bx</code>)" if f.get("has_air_brakes") else "No", False),
            ])
        body.append(
            _render_table(
                [
                    ("Flight", False),
                    ("Rumoca Apogee [m]", True),
                    ("Measured [m]", True),
                    ("Err [m]", True),
                    ("Rel Err", True),
                    ("t_apo Sim / Meas [s]", True),
                    ("Err [s]", True),
                    ("z_AGL RMSE [m]", True),
                    ("Py Solve [ms]", True),
                    ("Py RTF", True),
                ],
                t1_rows,
            )
        )
        body.append(
            _render_table(
                [
                    ("Flight", False),
                    ("v_z Peak Sim / Meas [m/s]", True),
                    ("v_z RMSE [m/s]", True),
                    ("a_z Peak Sim / Meas [m/s²]", True),
                    ("a_z RMSE All / Coast [m/s²]", True),
                    ("GNSS Horiz RMSE / Apo [m]", True),
                    ("Rail Exit [s / m/s]", True),
                    ("Peak Mach", True),
                    ("AirBrakes", False),
                ],
                t2_rows,
            )
        )
        body.append(
            '<p class="note">Ascent-only ECI/WGS-84/J2 propagation (no parachutes or rail-button forces); errors vs measured flight telemetry with zero tuning. '
            "Camões COTS <code>filtered_acceleration</code> is low-pass filtered across motor burn; Cavour uses calibrated barometric <code>z_AGL</code>/<code>v_z</code> channels.</p>"
        )
    else:
        body.append('<p class="note">No RocketPy validation metrics found.</p>')
    if has_plot("plots/rocketpy_ascent_validation.png"):
        body.append(_figure("plots/rocketpy_ascent_validation.png", "RocketPy ascent validation", "All 4 RocketPy flights: altitude AGL, vertical velocity/accel vs measured onboard telemetry."))
    if has_plot("plots/rocketpy_camoes_gnss.png"):
        body.append(_figure("plots/rocketpy_camoes_gnss.png", "Camoes GNSS and AirBrakes", "Técnico Camões 3D GNSS ground track vs launch pad, plus recorded AirBrakes deployment and axial drag."))

    if isinstance(rpy, dict) and any(
        f.get("rp_solve_time_ms") is not None or f.get("c99_solve_time_ms") is not None
        for f in rpy.get("flights", [])
    ):
        body.append('<h3 id="rocketpy-runtime">Ascent-Only Runtime Comparison (CPU, Launch &rarr; Apogee)</h3>')
        rt_rows = []
        ext_times = []
        for f in rpy["flights"]:
            if isinstance(f.get("extract_time_ms"), (int, float)):
                ext_times.append(float(f["extract_time_ms"]))
            d_apo = None
            if isinstance(f.get("c99_apogee_m"), (int, float)) and isinstance(f.get("apogee_sim_m"), (int, float)):
                d_apo = float(f["c99_apogee_m"]) - float(f["apogee_sim_m"])
            c99_spd = f.get("c99_speedup_vs_rp")
            c99_spd_s = f"<strong>{_fmt(c99_spd, '.1f', '×')}</strong>" if isinstance(c99_spd, (int, float)) else "—"
            py_spd = f.get("py_speedup_vs_rp")
            py_spd_s = _fmt(py_spd, ".1f", "×") if isinstance(py_spd, (int, float)) else "—"
            rt_rows.append([
                (_esc(f["name"]), False),
                (_fmt(f.get("t_apo_sim_s"), ".2f"), True),
                (_fmt(f.get("rp_solve_time_ms"), ".1f"), True),
                (_fmt(f.get("solve_time_ms"), ".1f"), True),
                (py_spd_s, True),
                (f'<strong>{_fmt(f.get("c99_solve_time_ms"), ".2f")}</strong>', True),
                (c99_spd_s, True),
                (_fmt_rtf(f.get("c99_rtf")), True),
                (_fmt(d_apo, ".2f", signed=True), True),
            ])
        body.append(
            _render_table(
                [
                    ("Flight", False),
                    ("t_apo [s]", True),
                    ("RocketPy (Py/LSODA) [ms]", True),
                    ("Rumoca (Py/LSODA) [ms]", True),
                    ("Py vs RP", True),
                    ("Rumoca (C99/DOPRI5) [ms]", True),
                    ("C99 vs RP", True),
                    ("C99 RTF", True),
                    ("C99 vs Py ΔApo [m]", True),
                ],
                rt_rows,
            )
        )
        cpu_lbl = f'{rpy.get("cpu_count", "?")} cores ({_esc(rpy.get("cpu_model", "CPU"))})'
        ext_med = _fmt(sorted(ext_times)[len(ext_times) // 2], ".1f") if ext_times else "—"
        body.append(
            f'<p class="note">CPU: {cpu_lbl}. One-time <code>extract_rocketpy_params</code> median: {ext_med} ms/rocket. '
            "Camões executes the identical <code>actuation.csv</code> AirBrakes schedule in both RocketPy and Rumoca. "
            "<code>Rumoca (Py/LSODA)</code> matches RocketPy's <code>scipy.integrate.LSODA</code> settings "
            "(<code>rtol=1e-6</code>, <code>atol=[1e-3]*6 + [1e-6]*4 + [1e-3]*3</code>, <code>max_step=∞</code>), "
            "timing free-flight ascent ODE integration over Rumoca's compiled C plant via <code>ctypes</code> "
            "(excluding rail loop and post-solve telemetry replay) with a pre-sampled 41×41 bilinear AirBrakes grid on Camões. "
            "<code>RocketPy (Py/LSODA)</code> times <code>Flight(..., terminate_on_apogee=True)</code> (lazy post-processing). "
            "<code>Rumoca (C99/DOPRI5)</code> runs the full native C99 rail + adaptive DOPRI5 ascent with zero Python callbacks "
            "and remains the top single-flight and OpenMP Monte Carlo showcase. "
            "<code>ctypes</code> C99 is used instead of JAX for scalar SciPy ODE callbacks because Python→XLA dispatch and JIT compilation "
            "are ~80×+ slower per scalar RHS call on CPU (JAX targets batched <code>vmap+lax.scan</code> rollouts).</p>"
        )

    if isinstance(rpy_mc, dict) and rpy_mc.get("modes"):
        body.append('<h3 id="rocketpy-mc">Monte Carlo Ascent Benchmark — Calisto Example (CPU Only)</h3>')
        modes = rpy_mc["modes"]
        mode_order = [
            "rp_serial",
            "rp_parallel",
            "rumoca_hybrid_1core",
            "rumoca_hybrid_omp",
            "rumoca_param_1core",
            "rumoca_param_omp",
        ]
        mc_rows = []
        for mk in mode_order:
            md = modes.get(mk)
            if not md:
                continue
            cores = int(md.get("cpu_cores", 1))
            spd_key = "speedup_vs_rp_serial" if cores == 1 else "speedup_vs_rp_parallel"
            spd_val = md.get(spd_key)
            if mk in ("rp_serial", "rp_parallel"):
                spd_s = "1.0× (base)"
            else:
                spd_s = f"<strong>{_fmt(spd_val, '.1f', '×')}</strong>" if isinstance(spd_val, (int, float)) else "—"
            proj_s = _fmt(md.get("projected_1000_s"), ".2f")
            if int(md.get("n_sims", 0) or 0) != 1000:
                proj_s = f"{proj_s} (est.)"
            apo_s = f'{_fmt(md.get("apogee_agl_mean_m"), ".1f")} ± {_fmt(md.get("apogee_agl_std_m"), ".1f")}'
            mc_rows.append([
                (_esc(md.get("label", mk)), False),
                (str(cores), True),
                (str(md.get("n_sims", "—")), True),
                (_fmt(md.get("total_wall_s"), ".2f"), True),
                (_fmt(md.get("ms_per_sim"), ".2f"), True),
                (_fmt(md.get("sims_per_s"), ".1f"), True),
                (proj_s, True),
                (spd_s, True),
                (apo_s, True),
            ])
        body.append(
            _render_table(
                [
                    ("Mode (Ascent Only)", False),
                    ("CPU Cores", True),
                    ("Runs (N)", True),
                    ("Total Wall [s]", True),
                    ("Per-Sim [ms]", True),
                    ("Throughput [sims/s]", True),
                    ("1,000-Sim Wall [s]", True),
                    ("Speedup vs RocketPy", True),
                    ("Apogee AGL Mean ± 1σ [m]", True),
                ],
                mc_rows,
            )
        )
        hyb_1 = modes.get("rumoca_hybrid_1core", {})
        hyb_omp = modes.get("rumoca_hybrid_omp", {})
        hyb_note = ""
        if hyb_1.get("sample_wall_s") is not None:
            hyb_note = (
                f' Hybrid row splits into {_fmt(hyb_1.get("sample_wall_s"), ".2f")} s Python <code>Stochastic*</code> sampling/extraction '
                f'+ {_fmt(hyb_1.get("solve_wall_s"), ".3f")} s C99 solve (1c) / {_fmt(hyb_omp.get("solve_wall_s"), ".3f")} s ({hyb_omp.get("cpu_cores", "?")}c OpenMP).'
            )
        body.append(
            '<p class="note">Official RocketPy Calisto example (<code>Cesaroni M1670</code>, Portugal site, deterministic offline wind profile, no parachutes, <code>terminate_on_apogee=True</code>). '
            "1,000-sim wall times marked <code>(est.)</code> are linearly scaled from measured <code>N</code> runs; the OpenMP parametric C99 row executes all 1,000 simulations."
            f"{hyb_note}</p>"
        )
    if has_plot("plots/rocketpy_mc_benchmark.png"):
        body.append(_figure("plots/rocketpy_mc_benchmark.png", "RocketPy vs Rumoca Monte Carlo benchmark", "Ascent-only per-flight CPU runtime (log scale), Calisto MC apogee distribution, and horizontal apogee dispersion."))

    # Section 7: Ascent-to-Orbit
    body.append('<h2 id="ascent-to-orbit">7. Two-Stage Rocket Ascent-to-Orbit Verification (RocketPlant6DOF)</h2>')
    if isinstance(ato, dict) and ato.get("nominal") and ato.get("orbital"):
        ato_rows = []
        for label, key in [("Nominal Case 17 (re-entry)", "nominal"), ("Orbital Insertion (8 h)", "orbital")]:
            entry = ato[key]
            bo = entry.get("burnout_elements", {})
            outcome = f'Re-entry @ {_fmt(entry.get("t_impact") / 60.0 if isinstance(entry.get("t_impact"), (int, float)) else None, ".1f")} min' if entry.get("impacted") else f'{_fmt(entry.get("n_orbits"), ".2f")} orbits'
            ato_rows.append([
                (_esc(label), False),
                (f'{_fmt(entry.get("pitch_deg"), ".2f")}° / {_fmt(entry.get("coast_s"), ".2f")} s', True),
                (_fmt(bo.get("alt_km"), ".1f"), True),
                (_fmt(bo.get("v_mag_mps"), ".1f"), True),
                (_fmt(bo.get("fpa_deg"), ".2f", "°"), True),
                (f'{_fmt(bo.get("hp_km"), ".1f")} × {_fmt(bo.get("ha_km"), ".1f")}', True),
                (outcome, False),
                (_fmt(entry.get("rel_e_j2_drift"), ".2e"), True),
                (_fmt(entry.get("rel_h_drift"), ".2e"), True),
                (_fmt(entry.get("max_q_err_orb"), ".2e"), True),
                (_fmt(entry.get("solve_ms"), ".1f"), True),
                (_fmt_rtf(entry.get("solve_rtf")), True),
            ])
        body.append(
            _render_table(
                [
                    ("Scenario", False),
                    ("Pitch / Coast", True),
                    ("BO Alt [km]", True),
                    ("BO Speed [m/s]", True),
                    ("BO FPA", True),
                    ("hp × ha [km]", True),
                    ("Outcome", False),
                    ("Rel J2 E Drift", True),
                    ("Rel |h| Drift", True),
                    ("Max |‖q‖−1|", True),
                    ("Solve [ms]", True),
                    ("RTF", True),
                ],
                ato_rows,
            )
        )
    if has_plot("plots/ascent_to_orbit.png"):
        body.append(_figure("plots/ascent_to_orbit.png", "Ascent to orbit verification", "Unmodified 14-state RocketPlant6DOF extended from launch to 8 h orbital propagation (open-loop and closed-loop TVC)."))

    gnc_entries = [ato[k] for k in ("gnc_mekf", "gnc_ukf") if isinstance(ato, dict) and isinstance(ato.get(k), dict)]
    if gnc_entries:
        body.append("<h3>Closed-Loop GNC Circular-Orbit Insertion (5 Hz / ±15° TVC, LN-200S IMU, TR-2S LEO GPS)</h3>")
        gnc_rows = []
        for entry in gnc_entries:
            bo = entry.get("burnout_elements", {})
            outcome = (
                f'Re-entry @ {_fmt(entry.get("t_impact") / 60.0 if isinstance(entry.get("t_impact"), (int, float)) else None, ".1f")} min'
                if entry.get("impacted")
                else f'{_fmt(entry.get("n_orbits"), ".2f")} orbits'
            )
            gnc_rows.append([
                (_esc(str(entry.get("nav_filter", "")).upper()), False),
                (_fmt(entry.get("coast_s"), ".1f", " s"), True),
                (f'{_fmt(bo.get("hp_km"), ".1f")} × {_fmt(bo.get("ha_km"), ".1f")}', True),
                (_fmt(bo.get("ecc"), ".5f"), True),
                (_fmt(bo.get("inc_deg"), ".3f", "°"), True),
                (outcome, False),
                (_fmt(entry.get("max_tvc_deg"), ".2f", "°"), True),
                (_fmt(entry.get("gems_peak_deg"), ".1f", "°"), True),
                (_fmt(entry.get("nav_pos_rmse_m"), ".2f", " m"), True),
                (_fmt(entry.get("nav_vel_rmse_mps"), ".3f", " m/s"), True),
                (_fmt(entry.get("nav_att_rmse_deg"), ".3f", "°"), True),
                (_fmt(entry.get("nav_pos_3sig_pct"), ".1f", "%"), True),
            ])
        body.append(
            _render_table(
                [
                    ("Nav Filter", False),
                    ("Coast", True),
                    ("hp × ha [km]", True),
                    ("Eccentricity", True),
                    ("Inc", True),
                    ("Outcome (8 h)", False),
                    ("Peak TVC", True),
                    ("GEMS Max", True),
                    ("Pos RMSE", True),
                    ("Vel RMSE", True),
                    ("Att RMSE", True),
                    ("Pos 3σ", True),
                ],
                gnc_rows,
            )
        )
        body.append('<h4 id="ascent-to-orbit-runtime">Closed-Loop Ascent-to-Orbit Runtime</h4>')
        gnc_rt_rows = []
        for entry in gnc_entries:
            t_bo2 = entry.get("t_bo2")
            ascent_wall = entry.get("ascent_wall_s")
            ascent_rtf = entry.get("ascent_rtf")
            if ascent_rtf is None and isinstance(t_bo2, (int, float)) and isinstance(ascent_wall, (int, float)) and ascent_wall > 0:
                ascent_rtf = t_bo2 / ascent_wall
            orbit_ms = entry.get("orbit_solve_ms")
            total_s = entry.get("total_s")
            if total_s is None and isinstance(ascent_wall, (int, float)) and isinstance(orbit_ms, (int, float)):
                total_s = ascent_wall + orbit_ms / 1000.0
            total_rtf = entry.get("solve_rtf")
            gnc_rt_rows.append([
                (_esc(str(entry.get("nav_filter", "")).upper()), False),
                (_fmt(t_bo2, ".2f", " s"), True),
                (_fmt(ascent_wall, ".2f", " s"), True),
                (_fmt_rtf(ascent_rtf), True),
                (_fmt(orbit_ms, ".1f"), True),
                (_fmt(total_s, ".2f", " s"), True),
                (_fmt_rtf(total_rtf), True),
            ])
        body.append(
            _render_table(
                [
                    ("Nav Filter", False),
                    ("Ascent Sim", True),
                    ("Ascent Wall", True),
                    ("Ascent RTF", True),
                    ("Orbit 8 h [ms]", True),
                    ("Total Wall", True),
                    ("Total RTF", True),
                ],
                gnc_rt_rows,
            )
        )
        body.append(
            '<p class="note">Closed-loop ascent runs a fixed <code>200 Hz</code> RK4 loop coupling unmodified '
            '<code>RocketPlant6DOF</code> (C99), 5 Hz TVC actuator, LN-200S IMU, 5 Hz TR-2S GPS, and Rumoca '
            '<code>StrapdownINS</code> navigation (MEKF/UKF), followed by adaptive DOP853 8 h J2 orbital propagation.</p>'
        )
        if has_plot("plots/ascent_to_orbit_gnc.png"):
            body.append(
                _figure(
                    "plots/ascent_to_orbit_gnc.png",
                    "Closed-loop GNC diagnostics",
                    "5 Hz / ±15° TVC gimbal response, Stage 1 loads, Stage 2 PEG + GEMS yaw weave, and Rumoca-driven MEKF/UKF estimation errors with ±3σ bounds.",
                )
            )
        if has_plot("plots/ascent_to_orbit_tvc.png"):
            body.append(
                _figure(
                    "plots/ascent_to_orbit_tvc.png",
                    "TVC commands and actuator response",
                    "Stage 1 and Stage 2 zoomed pitch/yaw TVC commands vs achieved gimbal angles, full-ascent cone deflection (MEKF vs UKF), and 5 Hz actuator tracking lag.",
                )
            )

    # Section 8: Models & Codegen
    body.append('<h2 id="models">8. Modelica Plants &amp; Multi-Target Codegen</h2>')
    if isinstance(plants, dict) and plants.get("plants"):
        prows = []
        for p in plants["plants"]:
            prows.append([
                (f'<code>{_esc(p["qname"])}</code>', False),
                (str(p["n_states"]), True),
                (str(p["n_inputs"]), True),
                (str(p["n_params"]), True),
                (str(p["n_algebraic_loops"]), True),
                ("Yes" if (p.get("balanced") and p.get("matched")) else "No", False),
                (", ".join(f"<code>{_esc(t)}</code>" for t in p.get("targets", [])), False),
            ])
        body.append(
            _render_table(
                [
                    ("Plant Model", False),
                    ("States", True),
                    ("Inputs", True),
                    ("Params", True),
                    ("Alg. Loops", True),
                    ("Balanced", False),
                    ("Targets", False),
                ],
                prows,
            )
        )
    if junit is not None:
        body.append(
            f'<p class="note">CI pytest summary: <strong>{junit["passed"]} passed</strong>, '
            f'{junit["failures"]} failed, {junit["errors"]} errors, {junit["skipped"]} skipped '
            f'({junit["tests"]} total).</p>'
        )

    index_path = output_dir / "index.html"
    index_path.write_text(
        _page_shell("Rumoca 6-DoF Simulator — Validation & Benchmarks", "style.css", "\n".join(body)),
        encoding="utf-8",
    )
    return index_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "build" / "site")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--build-dir", type=Path, default=REPO_ROOT / "build")
    parser.add_argument("--repo-url", default=DEFAULT_REPO_URL)
    args = parser.parse_args()

    idx = build_site(
        output_dir=args.output_dir,
        results_dir=args.results_dir,
        build_dir=args.build_dir,
        repo_url=args.repo_url,
    )
    print(f"[build-pages] wrote {idx}")


if __name__ == "__main__":
    main()
