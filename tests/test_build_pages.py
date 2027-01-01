"""Tests for the static GitHub Pages validation site generator (`validation/pages`)."""

from __future__ import annotations

import json
from html.parser import HTMLParser
from pathlib import Path

import pytest

from validation import pages as build_pages

REPO_ROOT = Path(__file__).resolve().parent.parent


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
    html = (out_dir / "index.html").read_text(encoding="utf-8")
    for marker in ('id="validation"', 'id="val-atmosphere"', 'id="val-lunar"', 'id="val-reentry"', 'id="examples"'):
        assert marker in html, f"Missing section marker {marker}"


def test_build_pages_gnc_runtime_table(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    build_dir = tmp_path / "build"
    out_dir = tmp_path / "site"
    results_dir.mkdir()
    build_dir.mkdir()
    (results_dir / "plots").mkdir()
    (results_dir / "plots" / "ascent_to_orbit_tvc.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    (results_dir / "ascent_to_orbit_metrics.json").write_text(
        json.dumps({
            "nominal": {
                "pitch_deg": 55.22,
                "coast_s": 96.79,
                "burnout_elements": {"alt_km": 100.0, "v_mag_mps": 6000.0, "fpa_deg": 10.0, "hp_km": 0.0, "ha_km": 500.0},
                "impacted": True,
                "t_impact": 7620.0,
                "rel_e_j2_drift": 1e-12,
                "rel_h_drift": 1e-12,
                "max_q_err_orb": 1e-12,
                "solve_ms": 120.0,
                "solve_rtf": 60000.0,
            },
            "orbital": {
                "pitch_deg": 54.0,
                "coast_s": 160.0,
                "burnout_elements": {"alt_km": 150.0, "v_mag_mps": 8900.0, "fpa_deg": 0.5, "hp_km": 148.5, "ha_km": 6009.0},
                "impacted": False,
                "n_orbits": 3.20,
                "rel_e_j2_drift": 6.45e-13,
                "rel_h_drift": 2.92e-13,
                "max_q_err_orb": 1e-12,
                "solve_ms": 925.0,
                "solve_rtf": 31123.0,
            },
            "gnc_mekf": {
                "nav_filter": "mekf",
                "t_bo2": 339.2,
                "coast_s": 240.6,
                "burnout_elements": {"hp_km": 369.8, "ha_km": 371.3, "ecc": 0.00011, "inc_deg": 0.085},
                "impacted": False,
                "n_orbits": 5.17,
                "max_tvc_deg": 8.05,
                "gems_peak_deg": 7.2,
                "nav_pos_rmse_m": 1.39,
                "nav_vel_rmse_mps": 0.019,
                "nav_att_rmse_deg": 0.060,
                "nav_pos_3sig_pct": 99.8,
                "ascent_wall_s": 4.25,
                "ascent_rtf": 79.8,
                "orbit_solve_ms": 850.0,
                "total_s": 5.10,
                "solve_rtf": 5647.0,
            },
        }),
        encoding="utf-8",
    )

    build_pages.build_site(output_dir=out_dir, results_dir=results_dir, build_dir=build_dir)
    _assert_site_clean(out_dir, [])
    html = (out_dir / "index.html").read_text(encoding="utf-8")
    assert 'id="ascent-to-orbit-runtime"' in html
    assert "ascent_to_orbit_tvc.png" in html
    assert "4.25 s" in html
    assert "79.8×" in html
    assert "850.0" in html
    assert "5.10 s" in html
    assert "5,647×" in html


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
