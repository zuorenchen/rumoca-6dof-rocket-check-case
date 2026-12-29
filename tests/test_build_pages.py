"""Tests for the static GitHub Pages validation site generator (`python/build_pages.py`)."""

from __future__ import annotations

import json
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import build_pages


class _LinkAndImgParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.refs: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag == "a" and attr_map.get("href"):
            self.refs.append(("href", attr_map["href"] or ""))
        elif tag == "img" and attr_map.get("src"):
            self.refs.append(("src", attr_map["src"] or ""))
        elif tag == "link" and attr_map.get("href"):
            self.refs.append(("link", attr_map["href"] or ""))


def _assert_site_clean(site_dir: Path, expected_cases: list[str]) -> None:
    assert (site_dir / ".nojekyll").exists()
    assert (site_dir / "style.css").exists()
    assert (site_dir / "index.html").exists()
    if expected_cases:
        assert (site_dir / "simupy" / "index.html").exists()
        for cid in expected_cases:
            assert (site_dir / "simupy" / f"{cid}.html").exists()

    # Build path/name tokens dynamically so `make secret-check` does not match this assertion.
    forbidden = (">nan<", ">None<", "/home/" + "antigravity", "/opt/" + "antigravity", "jet" + "ski")
    for html_path in sorted(site_dir.rglob("*.html")):
        text = html_path.read_text(encoding="utf-8")
        for bad in forbidden:
            assert bad not in text, f"Found forbidden token {bad!r} in {html_path}"

        parser = _LinkAndImgParser()
        parser.feed(text)
        for kind, ref in parser.refs:
            if ref.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target_part = ref.split("#", 1)[0]
            if not target_part:
                continue
            target = (html_path.parent / target_part).resolve()
            assert target.exists(), f"Broken {kind} {ref!r} in {html_path} -> {target}"


def test_build_pages_minimal_synthetic_fixture(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    build_dir = tmp_path / "build"
    out_dir = tmp_path / "site"
    results_dir.mkdir()
    build_dir.mkdir()
    (results_dir / "plots").mkdir()

    # Minimal JSONs without junit.xml or benchmark_metrics.json (graceful fallback)
    (results_dir / "nesc_metrics.json").write_text(
        json.dumps({
            "passive": [{
                "case_id": "Atmos_01",
                "description": "Dropped sphere, dragless",
                "n_sims": 6,
                "final_pos_err_ft": 0.0,
                "max_pos_err_ft": 0.001,
                "max_vel_err_fps": 0.0001,
                "max_alt_err_ft": 0.001,
                "max_euler_err_deg": 0.0,
                "max_rate_err_deg_s": 0.0,
                "ensemble_best_ft": 0.0,
                "ensemble_median_ft": 0.002,
                "solve_ms": 6.0,
                "solve_rtf": 5000.0,
            }],
            "case17": None,
            "orbital": [],
            "runtime_summary": {
                "atmos_passive_total_ms": 6.0,
                "atmos_passive_med_ms": 6.0,
                "atmos_17_py_ms": None,
                "orbital_total_ms": None,
                "orbital_med_ms": None,
                "orbital_min_rtf": None,
                "orbital_max_rtf": None,
                "all_37_total_ms": 6.0,
            },
        }),
        encoding="utf-8",
    )
    simupy_case_dir = results_dir / "plots" / "simupy_style" / "Atmos_01"
    simupy_case_dir.mkdir(parents=True)
    # Minimal PNG placeholder bytes
    png_bytes = b"\x89PNG\r\n\x1a\n"
    (simupy_case_dir / "Atmos_01_geodetic_pos.png").write_bytes(png_bytes)
    (simupy_case_dir / "Atmos_01_geodetic_pos_delta.png").write_bytes(png_bytes)
    (results_dir / "plots" / "simupy_style" / "manifest.json").write_text(
        json.dumps([{
            "case_id": "Atmos_01",
            "labels": ["01", "04"],
            "skipped": [],
            "groups": [{
                "slug": "geodetic_pos",
                "title": "Geodetic Position",
                "abs_file": "Atmos_01/Atmos_01_geodetic_pos.png",
                "delta_file": "Atmos_01/Atmos_01_geodetic_pos_delta.png",
            }],
        }]),
        encoding="utf-8",
    )

    build_pages.build_site(output_dir=out_dir, results_dir=results_dir, build_dir=build_dir)
    _assert_site_clean(out_dir, ["Atmos_01"])


def test_build_pages_real_outputs(tmp_path: Path) -> None:
    results_dir = REPO_ROOT / "results"
    if not (results_dir / "nesc_metrics.json").exists():
        pytest.skip("results/nesc_metrics.json not generated yet")

    out_dir = tmp_path / "site"
    build_pages.build_site(output_dir=out_dir, results_dir=results_dir, build_dir=REPO_ROOT / "build")

    manifest_path = results_dir / "plots" / "simupy_style" / "manifest.json"
    expected_cases = [e["case_id"] for e in json.loads(manifest_path.read_text(encoding="utf-8"))] if manifest_path.exists() else []
    assert len(expected_cases) == 37
    _assert_site_clean(out_dir, expected_cases)
    index_html = (out_dir / "index.html").read_text(encoding="utf-8")
    if (results_dir / "rocketpy_metrics.json").exists():
        assert "Rumoca (Py/LSODA)" in index_html
    if (results_dir / "rocketpy_mc_metrics.json").exists():
        assert 'id="rocketpy-runtime"' in index_html
        assert 'id="rocketpy-mc"' in index_html
        assert "rocketpy_mc_benchmark.png" in index_html
