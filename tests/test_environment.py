"""Unit tests for Modelica Environment, Math, Vehicle, and Python IC transforms."""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from c_plant_wrapper import CPlant
from ic_builder import FT2M, LBF2N, SLUG2KG, build_eci_ic

BUILD_DIR = REPO_ROOT / "build"
SIM04_CSV = REPO_ROOT / "reference" / "data" / "Atmos_17" / "Atmos_17_TwoStageRocketToOrbit" / "Atmos_17_sim_04.csv"


def _rocket_plant() -> CPlant:
    return CPlant(
        BUILD_DIR / "librocket_plant.so",
        BUILD_DIR / "c_rocket" / "RocketSim_Plant_RocketPlant6DOF_ode.h",
    )


def test_ic_builder_matches_sim04_row0() -> None:
    with SIM04_CSV.open() as fp:
        row0 = next(csv.DictReader(fp))
    r0, v0, q0, w0 = build_eci_ic(
        0.0, 0.0, 0.0, (0.0, 0.0, -0.32808399), (0.0, 55.22, 90.0), (0.0, 0.0, 0.0)
    )
    assert math.isclose(r0[0] / FT2M, float(row0["eiPosition_ft_X"]), rel_tol=1e-11)
    assert math.isclose(r0[1], 0.0, abs_tol=1e-9)
    # NESC IC table rounds 0.1 m/s = 0.328083989501 ft/s to 8 digits (-0.32808399)
    assert math.isclose(v0[0] / FT2M, float(row0["eiVelocity_ft_s_X"]), rel_tol=1e-8)
    assert math.isclose(v0[1] / FT2M, float(row0["eiVelocity_ft_s_Y"]), rel_tol=1e-11)
    assert math.isclose(np.linalg.norm(q0), 1.0, abs_tol=1e-15)
    assert math.isclose(math.degrees(w0[1]), float(row0["bodyAngularRateWrtEi_deg_s_Pitch"]), rel_tol=1e-9)


def test_rocket_t0_environment_and_aero_vs_sim04() -> None:
    plant = _rocket_plant()
    r0, v0, q0, w0 = build_eci_ic(
        0.0, 0.0, 0.0, (0.0, 0.0, -0.32808399), (0.0, 55.22, 90.0), (0.0, 0.0, 0.0)
    )
    p = plant.make_params(dict(
        r_start=r0, v_start=v0, q_start=q0, omega_start=w0,
        m_start=314000.0, k_jet=0.5, qnorm_gain=1.0, use_smooth_aero=0.0,
        stage1_cmd=1.0, stage2_cmd=0.0, staged_cmd=0.0,
        F_ctrl_bx=0.0, F_ctrl_by=0.0, F_ctrl_bz=0.0,
        M_ctrl_bx=0.0, M_ctrl_by=0.0, M_ctrl_bz=0.0,
    ))
    x0 = np.concatenate([r0, v0, q0, w0, [314000.0]])
    y = plant.refresh(0.0, x0, p)

    with SIM04_CSV.open() as fp:
        row0 = next(csv.DictReader(fp))

    assert math.isclose(y[plant.y_slot("local_grav_m_s2")] / FT2M, float(row0["localGravity_ft_s2"]), rel_tol=1e-10)
    assert math.isclose(y[plant.y_slot("alt_m")], 0.0, abs_tol=1e-8)
    assert math.isclose(y[plant.y_slot("T_K")] * 1.8, float(row0["ambientTemperature_dgR"]), rel_tol=1e-10)
    assert math.isclose(y[plant.y_slot("rho_kg_m3")] * (FT2M**3) / SLUG2KG, float(row0["airDensity_slug_ft3"]), rel_tol=1e-5)
    assert math.isclose(y[plant.y_slot("a_sound_m_s")] / FT2M, float(row0["speedOfSound_ft_s"]), rel_tol=1e-5)
    eul = y[plant.y_slot("euler_rpy_deg") : plant.y_slot("euler_rpy_deg") + 3]
    assert math.isclose(eul[1], 55.22, abs_tol=1e-10)
    assert math.isclose(eul[2], 90.0, abs_tol=1e-10)
    fa = y[plant.y_slot("F_aero_b") : plant.y_slot("F_aero_b") + 3] / LBF2N
    assert math.isclose(fa[0], float(row0["aero_bodyForce_lbf_X"]), rel_tol=1e-4)
    assert math.isclose(fa[2], float(row0["aero_bodyForce_lbf_Z"]), rel_tol=1e-4)


def test_us76_density_cutoff_above_86km() -> None:
    plant = _rocket_plant()
    r0, v0, q0, w0 = build_eci_ic(
        0.0, 0.0, 90000.0 / FT2M, (0.0, 0.0, -1000.0), (0.0, 55.22, 90.0), (0.0, 0.0, 0.0)
    )
    p = plant.make_params(dict(
        r_start=r0, v_start=v0, q_start=q0, omega_start=w0,
        stage1_cmd=0.0, stage2_cmd=0.0, staged_cmd=0.0,
        F_ctrl_bx=0.0, F_ctrl_by=0.0, F_ctrl_bz=0.0,
        M_ctrl_bx=0.0, M_ctrl_by=0.0, M_ctrl_bz=0.0,
    ))
    y = plant.refresh(0.0, np.concatenate([r0, v0, q0, w0, [134000.0]]), p)
    assert y[plant.y_slot("alt_m")] > 86000.0
    assert y[plant.y_slot("T_K")] == 0.0
    assert y[plant.y_slot("P_Pa")] == 0.0
    assert y[plant.y_slot("rho_kg_m3")] == 0.0
    assert y[plant.y_slot("a_sound_m_s")] == 0.0
    assert y[plant.y_slot("mach")] == 0.0
    assert y[plant.y_slot("qbar_Pa")] == 0.0
