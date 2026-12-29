"""Verification tests for two-stage rocket ascent-to-orbit continuation in RocketPlant6DOF."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import run_ascent_to_orbit as ato


def test_nominal_case17_continuation_reenters_earth() -> None:
    """Extending nominal NESC Case 17 (55.22 deg, 96.79 s coast) reaches ~6975 km apogee then impacts."""
    res = ato.run_launch_continuation(pitch_deg=55.22, coast_s=96.79, t_end=10000.0, stop_on_impact=True)
    bo = res["burnout_elements"]
    assert bo["eps_2body_j_kg"] < 0.0
    assert bo["hp_km"] < 0.0
    assert bo["ha_km"] > 6500.0
    assert res["impacted"] is True
    assert res["t_impact"] is not None and 2000.0 < res["t_impact"] < 10000.0


def test_two_stage_rocket_achieves_and_sustains_orbit(tmp_path: Path) -> None:
    """Unmodified RocketPlant6DOF launched at 54.0 deg with 160 s coast sustains 3+ closed orbits over 8 h."""
    res = ato.run_launch_continuation(pitch_deg=54.0, coast_s=160.0, t_end=28800.0, stop_on_impact=True)
    bo = res["burnout_elements"]

    assert res["impacted"] is False
    assert bo["eps_2body_j_kg"] < 0.0
    assert 0.0 < bo["ecc"] < 1.0
    assert bo["hp_km"] > 140.0
    assert res["min_orb_alt_km"] > 100.0
    assert res["n_orbits"] >= 3.0

    # Long-horizon J2 energy, angular-momentum, and quaternion-norm conservation
    assert res["rel_e_j2_drift"] < 1e-10
    assert res["rel_h_drift"] < 1e-10
    assert res["max_q_err_orb"] < 1e-9

    csv_path = tmp_path / "ascent_to_orbit.csv"
    ato.write_trajectory_csv(csv_path, res)
    assert csv_path.exists() and csv_path.stat().st_size > 1000


def test_tvc_actuator_lpf_cone_clamp_and_wrench() -> None:
    import math

    import gnc_hardware as hw
    import numpy as np

    act = hw.TVCActuator(hw.TVCActuatorSpec(cutoff_hz=5.0, max_gimbal_deg=15.0, cone_clamp=True))
    # Exact 5 Hz 1st-order LPF step response
    cmd = np.array([math.radians(10.0), 0.0])
    dt = 0.05
    d_out = act.step_exact(cmd, dt)
    expected = cmd[0] * (1.0 - math.exp(-2.0 * math.pi * 5.0 * dt))
    assert abs(d_out[0] - expected) < 1e-12
    assert abs(d_out[1]) < 1e-15

    # Circular 15 deg cone saturation clamp
    clamped = act.clamp_angles(np.radians([15.0, 15.0]))
    assert abs(math.degrees(float(np.linalg.norm(clamped))) - 15.0) < 1e-12

    # Incremental wrench exact cosine loss & zero roll torque
    dy, dz = math.radians(6.0), math.radians(-4.0)
    f_ctrl, m_ctrl = act.wrench(np.array([dy, dz]), hw.S1_THRUST_N, hw.S1_M_FULL, staged=False)
    assert abs(f_ctrl[0] - hw.S1_THRUST_N * (math.cos(dy) * math.cos(dz) - 1.0)) < 1e-6
    assert abs(m_ctrl[0]) < 1e-15
    assert m_ctrl[1] != 0.0 and m_ctrl[2] != 0.0


def test_sensor_lever_arm_and_staging_continuity() -> None:
    import gnc_controller as gc
    import gnc_hardware as hw
    import numpy as np

    r_s1 = np.array([6378137.0, 120.0, -45.0])
    v_s1 = np.array([50.0, 1200.0, 15.0])
    q = gc.so3_exp(np.array([0.05, -0.25, 0.15]))
    w = np.array([0.03, -0.04, 0.02])
    c_ib = hw.quat_to_dcm(q)
    dx_fwd = np.array([hw.DELTA_XCG_STAGE_M, 0.0, 0.0])
    r_s2 = r_s1 + c_ib @ dx_fwd
    v_s2 = v_s1 + c_ib @ np.cross(w, dx_fwd)

    # GPS antenna stationary in ECI across staging CM jump
    gps = hw.GPSModel(hw.TR2S_LEO_LV_SPEC, seed=1, enable_noise=False)
    rg1, vg1 = gps.true_antenna_state_eci(r_s1, v_s1, q, w, hw.S1_M_EMPTY, staged=False)
    rg2, vg2 = gps.true_antenna_state_eci(r_s2, v_s2, q, w, hw.S2_M_FULL, staged=True)
    assert np.max(np.abs(rg2 - rg1)) < 1e-11
    assert np.max(np.abs(vg2 - vg1)) < 1e-11

    # IMU mount stationary in ECI across staging CM jump
    r_imu1 = r_s1 + c_ib @ hw.sensor_lever_arm_b(hw.DEFAULT_IMU_POS_VRS_M, hw.S1_M_EMPTY, staged=False)
    r_imu2 = r_s2 + c_ib @ hw.sensor_lever_arm_b(hw.DEFAULT_IMU_POS_VRS_M, hw.S2_M_FULL, staged=True)
    assert np.max(np.abs(r_imu2 - r_imu1)) < 1e-11

    # Exact lever-arm specific force kinematics (tangential + centripetal)
    imu = hw.IMUModel(hw.LN200S_SPEC, seed=1, enable_noise=False)
    w_dot = np.array([0.1, -0.2, 0.05])
    f_tot = np.array([hw.S2_THRUST_N, 0.0, 0.0])
    reading = imu.sample(0.0, f_tot, hw.S2_M_EMPTY, w, w_dot, staged=True, dt_s=0.005)
    r_b = hw.sensor_lever_arm_b(hw.DEFAULT_IMU_POS_VRS_M, hw.S2_M_EMPTY, staged=True)
    f_exp = f_tot / hw.S2_M_EMPTY + np.cross(w_dot, r_b) + np.cross(w, np.cross(w, r_b))
    assert np.max(np.abs(reading.f_meas_b - f_exp)) < 1e-10
    # LN-200S (+/-40 g) must NOT saturate at peak S2 burnout acceleration (~26.83 g)
    assert reading.saturated_accel is False
    assert reading.saturated_gyro is False


def test_mekf_and_ukf_consistency_short_segment() -> None:
    import gnc_controller as gc
    import gnc_hardware as hw
    import numpy as np

    backend = gc.RumocaINSBackend()
    x0 = np.array(
        [6378137.0, 0.0, 0.0, 0.0, 465.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=np.float64,
    )
    u = np.array([25.0, 0.5, -0.3, 0.01, -0.02, 0.005], dtype=np.float64)
    r_gps_wrt_imu = np.array(
        [
            hw.DEFAULT_IMU_POS_VRS_M[0] - hw.DEFAULT_GPS_POS_VRS_M[0],
            hw.DEFAULT_GPS_POS_VRS_M[1] - hw.DEFAULT_IMU_POS_VRS_M[1],
            hw.DEFAULT_GPS_POS_VRS_M[2] - hw.DEFAULT_IMU_POS_VRS_M[2],
        ]
    )
    p_base = backend.make_params(r_gps_wrt_imu, hw.LN200S_SPEC.gyro_bias_tau_s, hw.LN200S_SPEC.accel_bias_tau_s)
    dt = 0.005
    n_steps = 400  # 2.0 s

    # Generate truth trajectory using Rumoca StrapdownINS RK4
    x_true = [x0.copy()]
    for k in range(n_steps):
        x_true.append(backend.step_rk4(k * dt, dt, x_true[-1], u, p_base))

    rng = np.random.default_rng(7)
    states_final: dict[str, np.ndarray] = {}
    for kind in ("mekf", "ukf"):
        flt = (
            gc.ErrorStateMEKF(backend, x0, dt_nom_s=dt)
            if kind == "mekf"
            else gc.ManifoldUKF(backend, x0, dt_nom_s=dt)
        )
        for k in range(n_steps):
            t = k * dt
            imu_r = hw.IMUReading(
                t_s=t,
                f_meas_b=u[0:3] + rng.normal(0.0, 0.01, size=3),
                omega_meas_b=u[3:6] + rng.normal(0.0, 1e-4, size=3),
            )
            flt.predict(t, dt, imu_r)
            if (k + 1) % 40 == 0:
                z = backend.h_gps(t + dt, x_true[k + 1], u, p_base)
                gps_r = hw.GPSReading(
                    t_s=t + dt,
                    r_gps_eci=z[0:3] + rng.normal(0.0, 1.5, size=3),
                    v_gps_eci=z[3:6] + rng.normal(0.0, 0.05, size=3),
                )
                flt.update_gps(t + dt, gps_r)
        err = gc.boxminus(flt.x, x_true[-1])
        assert np.all(np.isfinite(flt.x))
        assert np.min(np.linalg.eigvalsh(flt.P)) > 0.0
        assert float(np.linalg.norm(err[0:3])) < 3.0
        assert float(np.linalg.norm(err[3:6])) < 0.3
        assert float(np.linalg.norm(err[6:9])) < 0.02
        states_final[kind] = flt.x.copy()

    # MEKF and UKF should closely agree on the smooth trajectory
    diff = gc.boxminus(states_final["mekf"], states_final["ukf"])
    assert float(np.linalg.norm(diff[0:3])) < 1.0
    assert float(np.linalg.norm(diff[3:6])) < 0.1


def test_closed_loop_circular_orbit_mekf() -> None:
    """Closed-loop GNC with MEKF, LN-200S, TR-2S LEO GPS, and 5 Hz / ±15° TVC achieves near-circular LEO."""
    res = ato.run_closed_loop_ascent_to_orbit(nav_filter="mekf", target_alt_km=370.0, t_end=28800.0, seed=42)
    bo = res["burnout_elements"]

    assert res["impacted"] is False
    assert bo["ecc"] < 0.005
    assert res["min_orb_alt_km"] > 330.0
    assert res["n_orbits"] >= 5.0
    assert res["max_tvc_deg"] <= 15.0 + 1e-6
    assert res["sat_accel_count"] == 0
    assert res["sat_gyro_count"] == 0
    assert res["nav_pos_rmse_m"] < 5.0
    assert res["nav_vel_rmse_mps"] < 0.1
    assert res["nav_att_rmse_deg"] < 0.2
    assert res["rel_e_j2_drift"] < 1e-10
    # Non-zero inclination (~0.085 deg from GEMS weave) induces ~3e-9 periodic J2 |h| oscillation
    assert res["rel_h_drift"] < 1e-8


def test_closed_loop_circular_orbit_ukf() -> None:
    """Closed-loop GNC with Manifold UKF matches MEKF and achieves near-circular LEO."""
    res = ato.run_closed_loop_ascent_to_orbit(nav_filter="ukf", target_alt_km=370.0, t_end=28800.0, seed=42)
    bo = res["burnout_elements"]

    assert res["impacted"] is False
    assert bo["ecc"] < 0.015
    assert res["min_orb_alt_km"] > 250.0
    assert res["n_orbits"] >= 4.5
    assert res["max_tvc_deg"] <= 15.0 + 1e-6
    assert res["sat_accel_count"] == 0
    assert res["sat_gyro_count"] == 0
    assert res["nav_pos_rmse_m"] < 10.0
    assert res["nav_vel_rmse_mps"] < 0.5
    assert res["nav_att_rmse_deg"] < 0.5


def test_closed_loop_crosswind_and_pad_tilt_dispersion() -> None:
    """15 m/s east crosswind + 2 deg pad tilt still achieves sustained orbit inside ±15° TVC."""
    res = ato.run_closed_loop_ascent_to_orbit(
        nav_filter="mekf",
        target_alt_km=370.0,
        t_end=10800.0,
        wind_e0_mps=15.0,
        pad_tilt_deg=2.0,
        seed=123,
    )
    bo = res["burnout_elements"]
    assert res["impacted"] is False
    assert res["min_orb_alt_km"] > 120.0
    assert bo["ecc"] < 0.05
    assert res["max_tvc_deg"] <= 15.0 + 1e-6
    assert res["sat_accel_count"] == 0
    assert res["sat_gyro_count"] == 0
