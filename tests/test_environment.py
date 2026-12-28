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

SIM04_CSV = REPO_ROOT / "reference" / "data" / "Atmos_17" / "Atmos_17_TwoStageRocketToOrbit" / "Atmos_17_sim_04.csv"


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
    plant = CPlant.from_build("rocket")
    r0, v0, q0, w0 = build_eci_ic(
        0.0, 0.0, 0.0, (0.0, 0.0, -0.32808399), (0.0, 55.22, 90.0), (0.0, 0.0, 0.0)
    )
    p = plant.make_params({
        "r_start": r0, "v_start": v0, "q_start": q0, "omega_start": w0,
        "m_start": 314000.0, "k_jet": 0.5, "qnorm_gain": 1.0, "use_smooth_aero": 0.0,
        "stage1_cmd": 1.0, "stage2_cmd": 0.0, "staged_cmd": 0.0,
        "F_ctrl_bx": 0.0, "F_ctrl_by": 0.0, "F_ctrl_bz": 0.0,
        "M_ctrl_bx": 0.0, "M_ctrl_by": 0.0, "M_ctrl_bz": 0.0,
    })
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
    plant = CPlant.from_build("rocket")
    r0, v0, q0, w0 = build_eci_ic(
        0.0, 0.0, 90000.0 / FT2M, (0.0, 0.0, -1000.0), (0.0, 55.22, 90.0), (0.0, 0.0, 0.0)
    )
    p = plant.make_params({
        "r_start": r0, "v_start": v0, "q_start": q0, "omega_start": w0,
        "stage1_cmd": 0.0, "stage2_cmd": 0.0, "staged_cmd": 0.0,
        "F_ctrl_bx": 0.0, "F_ctrl_by": 0.0, "F_ctrl_bz": 0.0,
        "M_ctrl_bx": 0.0, "M_ctrl_by": 0.0, "M_ctrl_bz": 0.0,
    })
    y = plant.refresh(0.0, np.concatenate([r0, v0, q0, w0, [134000.0]]), p)
    assert y[plant.y_slot("alt_m")] > 86000.0
    assert y[plant.y_slot("T_K")] == 0.0
    assert y[plant.y_slot("P_Pa")] == 0.0
    assert y[plant.y_slot("rho_kg_m3")] == 0.0
    assert y[plant.y_slot("a_sound_m_s")] == 0.0
    assert y[plant.y_slot("mach")] == 0.0
    assert y[plant.y_slot("qbar_Pa")] == 0.0


def test_orbital_environment_packages(tmp_path: Path) -> None:
    """Compile and verify EarthOrientation, GravityHarmonics, ThirdBodyEphemeris, ThermosphereMET, and solveSymmetric3x3."""
    import subprocess

    import rumoca

    mo_path = tmp_path / "ProbeOrbEnv.mo"
    mo_path.write_text("""
model ProbeOrbEnv
  import Constants = RocketSim.Constants;
  import EO = RocketSim.Environment.EarthOrientation;
  import GH = RocketSim.Environment.GravityHarmonics;
  import TB = RocketSim.Environment.ThirdBodyEphemeris;
  import MET = RocketSim.Environment.ThermosphereMET;
  import Geod = RocketSim.Environment.Geodesy;
  import Quat = RocketSim.Math.Quat;
  parameter Real r0[3] = {-4292653.41, 955168.47, 5139356.57};
  Real x(start = 1.0, fixed = true);
  output Real r_ecef[3];
  output Real g2[3];
  output Real g4[3];
  output Real g8[3];
  output Real g3[3];
  output Real lla[3];
  output Real met[2];
  output Real met_hi[2];
  output Real tau[3];
  output Real sol[3];
  Real M[3, 3];
  Real I_mat[3, 3];
  Real gast;
  Real radec[2];
equation
  der(x) = -0.01 * x;
  M = EO.rnpMatrix(Constants.jd_epoch_nesc_orb + Constants.dut1_nesc_orb / 86400.0, Constants.jd_epoch_nesc_orb + (Constants.leap_s_nesc_orb + 32.184) / 86400.0);
  gast = EO.gastRad(Constants.jd_epoch_nesc_orb + Constants.dut1_nesc_orb / 86400.0, Constants.jd_epoch_nesc_orb + (Constants.leap_s_nesc_orb + 32.184) / 86400.0);
  r_ecef = M * r0;
  g2 = GH.accelInverseSquare(r0, Constants.mu_orb);
  g4 = GH.accelECISelect(r0, M, Constants.mu_orb, 4.0);
  g8 = GH.accelECISelect(r0, M, Constants.mu_orb, 8.0);
  g3 = TB.sunMoonAccelECI(r0, Constants.jd_epoch_nesc_orb + (Constants.leap_s_nesc_orb + 32.184) / 86400.0);
  radec = TB.sunRaDecTOD(Constants.jd_epoch_nesc_orb + (Constants.leap_s_nesc_orb + 32.184) / 86400.0);
  lla = Geod.ecefToLLAEllipsoid(r_ecef, Constants.inv_f_orb);
  met = MET.state(lla[3], lla[1], lla[2], gast, radec[1], radec[2], Constants.jd_epoch_nesc_orb, 128.8, 128.8, 15.7);
  met_hi = MET.state(3.0e6, lla[1], lla[2], gast, radec[1], radec[2], Constants.jd_epoch_nesc_orb, 128.8, 128.8, 15.7);
  I_mat = [1.02e8, -6.96e6, -5.48e6; -6.96e6, 0.91e8, 5.90e5; -5.48e6, 5.90e5, 1.64e8];
  tau = GH.gravityGradientTorqueBody(r0, I_mat, Constants.mu_orb);
  sol = Quat.solveSymmetric3x3(I_mat, tau);
end ProbeOrbEnv;
""")
    sess = rumoca.Session(roots=[str(REPO_ROOT / "modelica")])
    model = sess.load(str(mo_path), model="ProbeOrbEnv")
    st = model.structure()
    assert st.is_balanced and st.is_matched and st.n_algebraic_loops == 0
    c_res = model.codegen("c-ode")
    c_files = []
    for f in c_res.files:
        out = tmp_path / Path(f.path).name
        out.write_text(f.content)
        if out.suffix == ".c":
            c_files.append(str(out))
    so_path = tmp_path / "libprobe_orb.so"
    subprocess.run(["gcc", "-O2", "-fPIC", "-shared", "-I", str(tmp_path), *c_files, "-lm", "-o", str(so_path)], check=True)
    probe = CPlant(so_path, tmp_path / "ProbeOrbEnv_ode.h")
    y = probe.refresh(0.0, np.array([1.0]), probe.make_params({}))

    def vec(name: str, n: int) -> np.ndarray:
        s = probe.y_slot(name)
        return y[s : s + n]

    r_ecef = vec("r_ecef", 3)
    lla = vec("lla", 3)
    g2, g4, g8, g3 = vec("g2", 3), vec("g4", 3), vec("g8", 3), vec("g3", 3)
    met, met_hi = vec("met", 2), vec("met_hi", 2)
    tau, sol = vec("tau", 3), vec("sol", 3)

    r0 = np.array([-4292653.41, 955168.47, 5139356.57])
    assert math.isclose(np.linalg.norm(r_ecef), np.linalg.norm(r0), rel_tol=1e-12)
    assert math.isclose(lla[2], 398252.76, abs_tol=2.0)
    assert np.allclose(g2, -3.98600436e14 * r0 / np.linalg.norm(r0) ** 3, rtol=1e-13)
    assert 1e-3 < np.linalg.norm(g4 - g2) < 5e-2  # J2-J4 dominant perturbation
    assert 1e-5 < np.linalg.norm(g8 - g4) < 5e-4  # degree 5-8 perturbation
    assert 1e-7 < np.linalg.norm(g3) < 5e-6  # Sun + Moon tidal accel magnitude
    assert 700.0 < met[0] < 1300.0 and 1e-13 < met[1] < 1e-10
    assert met_hi[1] == 0.0  # > 2500 km cutoff for escape orbit 06D

    # Verify against fetched NASA NESC SIM B row 0 (RNP < 0.02 m, 8x8 gravity < 1e-8 m/s^2, MET < 0.05 K & 0.02%)
    orb02_csv = REPO_ROOT / "reference" / "data" / "Orbit_02" / "Orbit_02_Propagation" / "Orbit_02_sim_B.csv"
    orb03b_csv = REPO_ROOT / "reference" / "data" / "Orbit_03B" / "Orbit_03B_Gravity" / "Orbit_03b_sim_B.csv"
    with orb02_csv.open() as fp:
        r02 = next(csv.DictReader(fp))
    with orb03b_csv.open() as fp:
        r03b = next(csv.DictReader(fp))
    r_ecef_ref = np.array([float(r02["gePosition_m_X"]), float(r02["gePosition_m_Y"]), float(r02["gePosition_m_Z"])])
    g8_ref = np.array([float(r03b["eiGravitation_m_s2_X"]), float(r03b["eiGravitation_m_s2_Y"]), float(r03b["eiGravitation_m_s2_Z"])])
    assert float(np.linalg.norm(r_ecef - r_ecef_ref)) < 0.02
    assert float(np.linalg.norm(g8 - g8_ref)) < 1.0e-8
    assert abs(float(met[0]) - float(r02["ambientTemperature_dgK"])) < 0.05
    assert math.isclose(float(met[1]), float(r02["airDensity_kg_m3"]), rel_tol=2.0e-4)

    # Verify I_mat * solveSymmetric3x3(I_mat, tau) == tau and tau . r0 == 0
    I_mat = np.array([[1.02e8, -6.96e6, -5.48e6], [-6.96e6, 0.91e8, 5.90e5], [-5.48e6, 5.90e5, 1.64e8]])
    assert np.allclose(I_mat @ sol, tau, rtol=1e-12, atol=1e-12)
    assert abs(float(np.dot(tau, r0))) < 1e-5
    expected_tau = (3.0 * 3.98600436e14 / np.linalg.norm(r0) ** 5) * np.cross(r0, I_mat @ r0)
    assert np.allclose(tau, expected_tau, rtol=1e-12)
