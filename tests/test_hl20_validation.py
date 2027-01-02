"""Validation tests for NASA HL-20 lifting-body aero database and unified_hl20 6-DoF plant."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.py.hl20_aero import HL20AeroModel, load_hl20_params
from sim.py.hl20_trim import solve_hl20_trim
from sim.py.plant_wrapper import CPlant
from sim.py.run_hl20 import run_all_hl20, run_static_shots


def test_hl20_vehicle_params_match_tm107580():
    vp = load_hl20_params()
    assert vp.S_ref_m2 == pytest.approx(286.45 * 0.3048**2, rel=1e-9)
    assert vp.c_bar_m == pytest.approx(28.240 * 0.3048, rel=1e-9)
    assert vp.b_span_m == pytest.approx(13.890 * 0.3048, rel=1e-9)
    assert vp.x_mrc_frac == pytest.approx(0.5400, abs=1e-9)
    assert vp.x_cg_frac == pytest.approx(0.5550, abs=1e-9)
    assert vp.dxcg_fwd_m == pytest.approx((0.5400 - 0.5550) * 28.240 * 0.3048, rel=1e-9)
    assert vp.mass_kg == pytest.approx(19100.0 * 4.4482216152605 / 9.80665, rel=1e-6)
    assert vp.Ixx_kg_m2 == pytest.approx(7512.0 * 1.3558179483314004, rel=1e-6)
    assert vp.Iyy_kg_m2 == pytest.approx(33594.0 * 1.3558179483314004, rel=1e-6)
    assert vp.Izz_kg_m2 == pytest.approx(35644.0 * 1.3558179483314004, rel=1e-6)


def test_hl20_static_shots_24_pass():
    res = run_static_shots(HL20AeroModel())
    assert res["n_shots"] == 24
    assert res["n_checks"] == 144
    assert res["all_pass"] is True
    assert res["max_err"] < 1e-7
    assert set(res["max_err_by_coeff"]) == {"CL", "CD", "CY", "CR", "CM", "CN"}
    assert all(v < 1e-7 for v in res["max_err_by_coeff"].values())


@pytest.mark.parametrize(
    "mach,alt_m,alpha_deg",
    [
        (0.6, None, 10.0),
        (0.8, None, 10.0),
        (0.95, None, 10.0),
        (1.2, None, 8.0),
        (1.6, None, 6.0),
        (2.0, None, 6.0),
        (2.5, None, 8.0),
        (3.0, None, 12.0),
        (3.5, None, 12.0),
        (4.0, None, 14.0),
    ],
)
def test_hl20_trim_equilibrium_on_unified_hl20(mach: float, alt_m: float | None, alpha_deg: float):
    plant = CPlant.from_build("unified_hl20")
    aero = HL20AeroModel()
    tr = solve_hl20_trim(plant, aero, mach=mach, alt_m=alt_m, alpha_deg=alpha_deg)
    assert abs(tr.qdot_rad_s2) < 1e-5
    assert abs(tr.CM_cm) < 1e-5
    assert tr.L_over_D > 0.5


def test_hl20_full_suite_pulses_and_entry_glide(tmp_path: Path):
    summary = run_all_hl20(out_dir=tmp_path)
    assert summary["static_shots"]["all_pass"] is True
    for key in ("M0p8", "M2p0", "M4p0"):
        p = summary["pitch_pulses"][key]
        assert p["all_finite"] is True
        assert abs(p["alpha_peak_deg"] - p["alpha0_deg"]) > 0.5
        assert abs(p["q_end_deg_s"]) < 2.0
    g = summary["entry_glide"]
    assert g["all_finite"] is True
    assert g["mach_start"] > 3.9
    assert g["mach_end"] < 0.75
    assert -5.0 < g["min_alpha_deg"]
    assert g["max_alpha_deg"] < 20.0
    assert (tmp_path / "hl20_summary.json").exists()
    data = json.loads((tmp_path / "hl20_summary.json").read_text())
    assert data["static_shots"]["n_shots"] == 24
    expected_appf = {
        f"{t}_{m}"
        for t in ("trim0", "trim2", "trim4")
        for m in ("pitch", "roll", "yaw", "sb")
    }
    assert set(data["appf_overlays"]) == expected_appf
    assert len(data["appf_overlays"]) == 12
    assert all(v["all_finite"] for v in data["appf_overlays"].values())


def test_hl20_appendix_f_ref_images_exist():
    ref_dir = REPO_ROOT / "validation" / "reentry" / "ref_images"
    ov_dir = ref_dir / "overlays"
    assert (ov_dir / "meta.json").exists()
    meta = json.loads((ov_dir / "meta.json").read_text())
    assert len(meta) == 48
    for fname in meta:
        p = ov_dir / fname
        assert p.exists() and p.stat().st_size > 1_000


def test_hl20_trim0_vs_dyad_matches_snapshot():
    from sim.py.hl20_trim0_dyad import run_trim0_vs_dyad

    res = run_trim0_vs_dyad(plot_out=None)
    errs = res["errors"]
    assert errs["alpha_deg"]["rmse"] < 0.08
    assert errs["q_deg_s"]["rmse"] < 0.12
    assert errs["de_cmd_deg"]["rmse"] < 0.35
    assert errs["dle_deg"]["rmse"] < 0.35
    assert errs["nz_g"]["rmse"] < 0.02
    en = res["errors_vs_nasa"]
    assert set(en) == {"alpha_deg", "q_deg_s", "de_cmd_deg", "dle_deg"}
    for ch in en.values():
        assert set(ch) == {"rumoca_rmse", "rumoca_max", "dyad_rmse", "dyad_max"}
        assert ch["rumoca_rmse"] < 0.4
        assert ch["dyad_rmse"] < 0.4
