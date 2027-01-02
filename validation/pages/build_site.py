"""Orchestrator and CLI entrypoint for building the static GitHub Pages validation site."""

from __future__ import annotations

import argparse
import html
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from validation.pages.html_utils import (
    DEFAULT_REPO_URL,
    REPO_ROOT,
    STYLE_CSS,
    _copy_plots,
    _esc,
    _load_json,
    _page_shell,
    _parse_junit,
    _resolve_git_sha,
)
from validation.pages.example_sections import (
    render_ascent_to_orbit_section,
    render_hl20_benchmark_section,
    render_models_section,
    render_rocketpy_section,
    render_runtimes_section,
    render_two_stage_lv_section,
)
from validation.pages.validation_sections import (
    render_case17_section,
    render_lunar_section,
    render_nesc_orbital_section,
    render_nesc_passive_section,
    render_reentry_section,
    render_simupy_section,
)
from validation.pages.hl20_appf_gallery import _build_hl20_appf_gallery
from validation.pages.simupy_gallery import _build_simupy_pages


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

    nesc_raw = _load_json(results_dir / "nesc_metrics.json")
    bench_raw = _load_json(results_dir / "benchmark_metrics.json")
    ato_raw = _load_json(results_dir / "ascent_to_orbit_metrics.json")
    el_raw = _load_json(results_dir / "two_stage_lv_ascent_metrics.json")
    rpy_raw = _load_json(results_dir / "rocketpy_metrics.json")
    rpy_mc_raw = _load_json(results_dir / "rocketpy_mc_metrics.json")
    plants_raw = _load_json(build_dir / "plants_manifest.json")
    lunar_raw = _load_json(results_dir / "lunar" / "lunar_summary.json")
    hl20_raw = _load_json(results_dir / "reentry" / "hl20_summary.json")
    hl20_bench_raw = _load_json(results_dir / "hl20_dyad_benchmark.json")

    nesc: dict[str, Any] | None = nesc_raw if isinstance(nesc_raw, dict) else None
    bench: dict[str, Any] | None = bench_raw if isinstance(bench_raw, dict) else None
    ato: dict[str, Any] | None = ato_raw if isinstance(ato_raw, dict) else None
    el: dict[str, Any] | None = el_raw if isinstance(el_raw, dict) else None
    rpy: dict[str, Any] | None = rpy_raw if isinstance(rpy_raw, dict) else None
    rpy_mc: dict[str, Any] | None = rpy_mc_raw if isinstance(rpy_mc_raw, dict) else None
    plants: dict[str, Any] | None = plants_raw if isinstance(plants_raw, dict) else None
    lunar: list[dict[str, Any]] | None = lunar_raw if isinstance(lunar_raw, list) else None
    hl20: dict[str, Any] | None = hl20_raw if isinstance(hl20_raw, dict) else None
    hl20_bench: dict[str, Any] | None = hl20_bench_raw if isinstance(hl20_bench_raw, dict) else None

    junit = _parse_junit(results_dir / "junit.xml")
    simupy_raw = _load_json(results_dir / "plots" / "simupy_style" / "manifest.json")
    simupy_manifest = simupy_raw if isinstance(simupy_raw, list) else []

    case_ids = _build_simupy_pages(output_dir, simupy_manifest, nesc, has_plot) if simupy_manifest else []
    _build_hl20_appf_gallery(output_dir, hl20, has_plot)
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
    if plants is not None and plants.get("rumoca_version"):
        meta_parts.append(f"rumoca {html.escape(str(plants['rumoca_version']))}")
    if rpy is not None and rpy.get("rocketpy_version"):
        meta_parts.append(f"rocketpy {html.escape(str(rpy['rocketpy_version']))}")
    meta_parts.append(f'<a href="{_esc(repo_url)}">GitHub</a>')
    meta_parts.append(f'<a href="{_esc(repo_url)}/blob/main/docs/nesc_errata.md">NESC Errata (16)</a>')

    body: list[str] = [
        "<h1>Rumoca 6-DoF Simulator — Validation &amp; Examples</h1>",
        f'<p class="meta">{" &middot; ".join(meta_parts)}</p>',
        (
            '<div class="toc">'
            '<div class="toc-group"><strong>Validation:</strong> '
            '<a href="#val-atmosphere">1. Atmosphere (01–10 &amp; 17)</a> &middot; '
            '<a href="#nesc-orbital">2. Orbital (02–11)</a> &middot; '
            '<a href="#val-lunar">3. Lunar (1–9b)</a> &middot; '
            '<a href="#val-reentry">4. Reentry HL-20</a> &middot; '
            '<a href="#simupy-plots">5. SimuPy</a>'
            '</div>'
            '<div class="toc-group"><strong>Examples:</strong> '
            '<a href="#runtimes">1. Run Time Benchmarks</a> &middot; '
            '<a href="#rocketpy">2. RocketPy &amp; Monte Carlo</a> &middot; '
            '<a href="#ascent-to-orbit">3. Ascent-to-Orbit</a> &middot; '
            '<a href="#two_stage_lv">4. Two-Stage LV</a> &middot; '
            '<a href="#models">5. Codegen</a> &middot; '
            '<a href="#hl20-dyad">6. HL-20 vs Dyad</a>'
            '</div>'
            '</div>'
        ),
        '<h1 id="validation" class="section-banner">Validation</h1>',
    ]
    body.extend(render_nesc_passive_section(nesc, case_link, has_plot))
    body.extend(render_case17_section(nesc, bench, simupy_set, has_plot))
    body.extend(render_nesc_orbital_section(nesc, case_link, has_plot))
    body.extend(render_lunar_section(lunar, has_plot))
    body.extend(render_reentry_section(hl20, has_plot))
    body.extend(render_simupy_section(case_ids, simupy_manifest))

    body.append('<h1 id="examples" class="section-banner examples">Examples</h1>')
    body.extend(render_runtimes_section(nesc, bench, rpy))
    body.extend(render_rocketpy_section(rpy, rpy_mc, has_plot))
    body.extend(render_ascent_to_orbit_section(ato, has_plot))
    body.extend(render_two_stage_lv_section(el, has_plot))
    body.extend(render_models_section(plants, junit))
    body.extend(render_hl20_benchmark_section(hl20_bench, has_plot))

    index_path = output_dir / "index.html"
    index_path.write_text(
        _page_shell("Rumoca 6-DoF Simulator — Validation & Examples", "style.css", "\n".join(body)),
        encoding="utf-8",
    )
    return index_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build static GitHub Pages validation site from CI outputs.")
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
