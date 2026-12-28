"""Unit and real-flight ascent validation tests for the optional RocketPy -> Rumoca bridge."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

rocketpy = pytest.importorskip("rocketpy")
from rocketpy.mathutils.vector_matrix import Matrix
from rocketpy.tools import euler313_to_quaternions

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from c_plant_wrapper import CPlant
from ic_builder import build_eci_ic

from rocketpy_bridge.examples import (
    build_all_examples,
    build_bella_lui,
    build_camoes,
    build_ndrt_2020,
)
from rocketpy_bridge.extractor import extract_rocketpy_params
from rocketpy_bridge.rumoca_flight import (
    P_RP_TO_AERO,
    T_NED_ENU,
    RumocaAscentFlight,
    launch_attitude_c_nb,
    quat_to_dcm,
)
from rocketpy_bridge.validate_examples import compare_with_telemetry


@pytest.mark.parametrize("inc,hdg,phi", [(90.0, 0.0, 0.0), (84.0, 133.0, 0.0), (89.0, 45.0, 0.35), (80.0, 270.0, -0.2)])
def test_launch_attitude_matches_rocketpy_euler313(inc: float, hdg: float, phi: float) -> None:
    psi = math.radians(-hdg)
    theta = math.radians(inc - 90.0)
    K_enu_rp = np.array(
        [[float(m) for m in row] for row in Matrix.transformation(euler313_to_quaternions(phi, theta, psi))],
        dtype=np.float64,
    )
    expected = T_NED_ENU @ K_enu_rp @ P_RP_TO_AERO
    got = launch_attitude_c_nb(inc, hdg, phi)
    np.testing.assert_allclose(got, expected, atol=1.0e-14)
    assert math.isclose(float(np.linalg.det(got)), 1.0, abs_tol=1.0e-14)
    np.testing.assert_allclose(got.T @ got, np.eye(3), atol=1.0e-14)


def test_extractor_signs_tail_to_nose_and_nose_to_tail() -> None:
    bella = build_bella_lui()
    ndrt = build_ndrt_2020()
    for case in (bella, ndrt):
        ext = extract_rocketpy_params(case.rocket, case.environment, rail_length=case.rail_length)
        p = ext.params
        assert p["nozzle_x_cdm"] < p["mot_xcm_tab"][0]  # nozzle aft of initial CM
        # Nose cone (surface 1) is always forward of fins (surface 2) along +x_b
        assert p["s1_xcp"][0] > p["s2_xcp"][0]
        # Fin roll damping coefficient must remain strictly positive (not clipped at >50)
        assert np.all(p["s2_cld"] > 20.0)
        assert np.all(p["mot_thrust_tab"] >= 0.0)
        assert np.all(p["mot_mdot_tab"] >= 0.0)
        assert np.all(p["env_rho_tab"] > 0.0)
        assert np.all(p["env_a_tab"] > 200.0)
        # Check exact CM sign against RocketPy com_to_cdm_function
        t0 = ext.burn_start_s
        expected_xcm0 = -float(case.rocket.com_to_cdm_function.get_value_opt(t0))
        assert math.isclose(float(p["mot_xcm_tab"][0]), expected_xcm0, abs_tol=1.0e-12)

    ext_bella = extract_rocketpy_params(bella.rocket, bella.environment, rail_length=bella.rail_length)
    assert float(ext_bella.params["s2_cld"][0]) > 90.0
    # tail_to_nose (csys=+1) with default 45 deg rail buttons -> +45 deg
    assert math.isclose(ext_bella.rail_button_phi_rad, math.radians(45.0), abs_tol=1.0e-12)

    ext_ndrt = extract_rocketpy_params(ndrt.rocket, ndrt.environment, rail_length=ndrt.rail_length)
    # nose_to_tail (csys=-1) with 45 deg rail buttons -> 2*pi - pi/4 = 315 deg
    assert math.isclose(ext_ndrt.rail_button_phi_rad, math.radians(315.0), abs_tol=1.0e-12)


def test_external_aero_wrench_inputs_exact_sensitivity() -> None:
    plant = CPlant.from_build("rocketpy")
    base = {
        "motor_on": 0.0,
        "F_aero_ext_bx": 0.0,
        "F_aero_ext_by": 0.0,
        "F_aero_ext_bz": 0.0,
        "M_aero_ext_bx": 0.0,
        "M_aero_ext_by": 0.0,
        "M_aero_ext_bz": 0.0,
    }
    p0 = plant.make_params(base)
    r0, v0, q0, _ = build_eci_ic(0.0, 0.0, 1000.0, (50.0, 0.0, -100.0), (0.0, 80.0, 45.0), (0.0, 0.0, 0.0))
    x0 = np.concatenate([r0, v0, q0, np.zeros(3)])
    dx0 = plant.rhs(0.0, x0, p0)

    p1 = plant.make_params({**base, "F_aero_ext_bx": 100.0, "M_aero_ext_bx": 10.0})
    dx1 = plant.rhs(0.0, x0, p1)

    C_ib = quat_to_dcm(q0)
    # Default mass = 10.0 kg -> +100 N along +x_b yields +10 m/s^2 along C_ib[:, 0]
    np.testing.assert_allclose(dx1[3:6] - dx0[3:6], 10.0 * C_ib[:, 0], atol=1.0e-11)
    # Default Ixx = 0.05 kg*m^2 -> +10 N*m roll torque yields +200 rad/s^2 in omega_b[0]
    assert math.isclose(float(dx1[10] - dx0[10]), 200.0, rel_tol=1.0e-11)


def test_four_real_flight_ascents_and_airbrakes_effect() -> None:
    cases = build_all_examples()
    for case in cases:
        t_apo_meas = float(case.measured.t[int(np.argmax(case.measured.alt_agl))])
        flight = RumocaAscentFlight(
            rocket=case.rocket,
            environment=case.environment,
            rail_length=case.rail_length,
            inclination=case.inclination,
            heading=case.heading,
            max_time=max(45.0, t_apo_meas * 1.8),
            air_brakes_schedule=case.air_brakes_schedule,
            coast_knots=case.coast_knots,
        )
        assert flight.reached_apogee
        assert flight.az[0] >= 0.0  # rail hold prevents unphysical -g pad free-fall
        m = compare_with_telemetry(case.key, case.name, flight, case.measured)
        assert abs(m.apogee_rel_err_pct) < 3.0, f"{case.name}: apogee rel err {m.apogee_rel_err_pct:+.2f}%"
        if case.key == "camoes":
            assert m.az_coast_rmse is not None and m.az_coast_rmse < 5.0

    # Confirm Camoes AirBrakes fed via F_aero_ext_bx meaningfully reduce apogee
    camoes = build_camoes()
    fl_on = RumocaAscentFlight(
        camoes.rocket,
        camoes.environment,
        camoes.rail_length,
        camoes.inclination,
        camoes.heading,
        max_time=45.0,
        air_brakes_schedule=camoes.air_brakes_schedule,
        coast_knots=camoes.coast_knots,
    )
    fl_off = RumocaAscentFlight(
        camoes.rocket,
        camoes.environment,
        camoes.rail_length,
        camoes.inclination,
        camoes.heading,
        max_time=45.0,
        air_brakes_schedule=None,
    )
    assert fl_on.apogee_agl < fl_off.apogee_agl - 10.0
