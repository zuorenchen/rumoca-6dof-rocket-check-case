"""Validation tests for all 17 NASA NESC 2023 Lunar check-cases on `unified_lunar`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.py.ic_builder import quat_err_deg
from sim.py.plant_wrapper import CPlant
from sim.py.run_lunar import (
    Grail320Handle,
    LunarEphemeris,
    run_lunar_case,
)

LUNAR_TOML_DIR = REPO_ROOT / "params" / "cases" / "lunar"
REF_JSON = REPO_ROOT / "params" / "lunar_ref_sim07.json"

ALL_LUNAR_STEMS = [p.stem for p in sorted(LUNAR_TOML_DIR.glob("lunar_*.toml"))]


def test_all_17_lunar_tomls_present():
    assert len(ALL_LUNAR_STEMS) == 17


def test_grail_binary_loads_and_matches_constants():
    g = Grail320Handle()
    r_test = np.array([1858000.0, 0.0, 0.0])
    g0 = g.accel_pam(0, r_test)
    g8 = g.accel_pam(8, r_test)
    g320 = g.accel_pam(320, r_test)
    assert np.all(np.isfinite(g0))
    assert np.all(np.isfinite(g8))
    assert np.all(np.isfinite(g320))
    assert abs(np.linalg.norm(g0) - 4902.8001224453001e9 / (1858000.0**2)) < 1e-12
    assert np.linalg.norm(g8 - g0) > 1e-6
    assert np.linalg.norm(g320 - g8) > 1e-7


@pytest.mark.parametrize("stem", ALL_LUNAR_STEMS)
def test_lunar_case_matches_nasa_sim07_checkpoints(stem: str, tmp_path: Path):
    plant = CPlant.from_build("unified_lunar")
    ephem = LunarEphemeris()
    grail320 = Grail320Handle() if stem == "lunar_03" else None
    toml_path = LUNAR_TOML_DIR / f"{stem}.toml"
    metrics = run_lunar_case(toml_path, plant, ephem, grail320=grail320, out_dir=tmp_path)
    assert metrics["all_finite"] is True

    # Compare against offline NASA sim_07 checkpoints (t=0, mid, end)
    refs = json.loads(REF_JSON.read_text(encoding="utf-8"))[metrics["case_id"]]
    sim = np.load(tmp_path / f"{stem}.npz")
    for pt in refs:
        idx = int(np.argmin(np.abs(sim["t"] - pt["t"])))
        assert abs(float(sim["t"][idx]) - pt["t"]) < 1e-6
        dr = float(np.linalg.norm(sim["r_mi"][idx] - np.asarray(pt["r_mi"])))
        dv = float(np.linalg.norm(sim["v_mi"][idx] - np.asarray(pt["v_mi"])))
        dq = quat_err_deg(sim["q_mi"][idx], np.asarray(pt["q_mi"]))
        dw = float(np.max(np.abs(sim["w_deg_s"][idx] - np.asarray(pt["w_deg_s"]))))
        # Tight tolerances: 7-day NRHO / 320x320 / 12-phase torque cases allow slightly wider numerical margin
        pos_tol = 2.0 if stem in ("lunar_03", "lunar_08", "lunar_08a", "lunar_08b", "lunar_08c", "lunar_08d") else 0.5
        att_tol = 0.05 if stem == "lunar_09b" else 0.01
        assert dr < pos_tol, f"{stem} t={pt['t']}s dr={dr:.3e} m"
        assert dv < 0.01, f"{stem} t={pt['t']}s dv={dv:.3e} m/s"
        assert dq < att_tol, f"{stem} t={pt['t']}s dq={dq:.3e} deg"
        assert dw < 0.01, f"{stem} t={pt['t']}s dw={dw:.3e} deg/s"
        if "r_sens" in pt:
            ds = float(np.linalg.norm(sim["r_sens"][idx] - np.asarray(pt["r_sens"])))
            assert ds < pos_tol, f"{stem} t={pt['t']}s ds={ds:.3e} m"
