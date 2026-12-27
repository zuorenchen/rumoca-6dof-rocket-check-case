"""Tests for SimuPy-Flight-style plotting wrapper reusing vendored nesc_testcase_helper.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import simupy_plots  # noqa: E402


def test_load_simupy_helper_preserves_argv_and_exposes_api() -> None:
    argv_before = list(sys.argv)
    helper = simupy_plots.load_simupy_helper()
    assert sys.argv == argv_before
    for attr in ("deg_diff", "plot_cols", "nesc_colors", "nesc_options"):
        assert hasattr(helper, attr)
    assert helper.nesc_options["interactive_mode"] is False
    assert helper.nesc_options["regression_test"] is False
    for lbl in ("A", "B", "C", "D", "soln"):
        assert lbl in helper.nesc_colors


def test_helper_deg_diff_wraps_across_180() -> None:
    helper = simupy_plots.load_simupy_helper()
    diff = helper.deg_diff(np.array([179.0]), np.array([-179.0]))
    assert np.isclose(diff[0], -2.0)


def test_generate_plots_subset_end_to_end(tmp_path: Path) -> None:
    cases = ["Atmos_01", "Atmos_02", "Atmos_17", "Orbit_02"]
    files, index_path = simupy_plots.generate_plots(cases=cases, output_dir=tmp_path)
    # 3 Atmos cases * 5 groups * 2 (abs + delta) + 1 Orbit case * 6 groups * 2 = 42 PNGs
    assert len(files) == 42
    for p in files:
        assert p.exists() and p.stat().st_size > 1000
    assert index_path.exists()
    text = index_path.read_text(encoding="utf-8")
    for cid in cases:
        assert cid in text
