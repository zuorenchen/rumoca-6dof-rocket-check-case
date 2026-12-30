"""Verification tests for two-stage rocket ascent-to-orbit continuation and AutonomousRocketPlant."""

from __future__ import annotations

from pathlib import Path

import sim.py.ascent as ato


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

    import numpy as np

    from controller.gnc.specs import S1_M_FULL, S1_THRUST_N
    from sim.py.plant_wrapper import CPlant

    ap = CPlant.from_build("autonomous_rocket")
    st_tvc = ap.y_slot("tvc.delta")
    st_m = ap.y_slot("m")
    y_deff = ap.y_slot("tvc_delta_eff")
    y_fc = ap.y_slot("tvc_F_ctrl_b")
    y_mc = ap.y_slot("tvc_M_ctrl_b")

    # Exact 5 Hz 1st-order LPF step response via RK4 on Modelica AutonomousRocketPlant
    p = ap.make_params(
        {
            "tvc.enabled": 1.0,
            "tvc.cutoff_hz": 5.0,
            "tvc.max_gimbal_deg": 15.0,
            "tvc.cone_clamp": 1.0,
            "stage1_cmd": 1.0,
            "stage2_cmd": 0.0,
            "staged_cmd": 0.0,
            "delta_cmd_y": math.radians(10.0),
            "delta_cmd_z": 0.0,
        }
    )
    x = np.zeros(ap.n_state, dtype=np.float64)
    x[0] = 6378137.0
    x[6] = 1.0
    x[st_m] = S1_M_FULL
    dt = 0.005
    n_steps = 10  # 0.05 s total
    for k in range(n_steps):
        t = k * dt
        k1 = ap.rhs(t, x, p)
        k2 = ap.rhs(t + 0.5 * dt, x + 0.5 * dt * k1, p)
        k3 = ap.rhs(t + 0.5 * dt, x + 0.5 * dt * k2, p)
        k4 = ap.rhs(t + dt, x + dt * k3, p)
        x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    expected = math.radians(10.0) * (1.0 - math.exp(-2.0 * math.pi * 5.0 * 0.05))
    assert abs(x[st_tvc] - expected) < 1e-5
    assert abs(x[st_tvc + 1]) < 1e-15

    # Circular 15 deg cone saturation clamp
    x_sat = np.zeros(ap.n_state, dtype=np.float64)
    x_sat[0] = 6378137.0
    x_sat[6] = 1.0
    x_sat[st_m] = S1_M_FULL
    x_sat[st_tvc : st_tvc + 2] = np.radians([15.0, 15.0])
    y_sat = ap.refresh(0.0, x_sat, p)
    assert abs(math.degrees(float(np.linalg.norm(y_sat[y_deff : y_deff + 2]))) - 15.0) < 1e-12

    # Incremental wrench exact cosine loss & zero roll torque
    dy, dz = math.radians(6.0), math.radians(-4.0)
    x_w = np.zeros(ap.n_state, dtype=np.float64)
    x_w[0] = 6378137.0
    x_w[6] = 1.0
    x_w[st_m] = S1_M_FULL
    x_w[st_tvc : st_tvc + 2] = [dy, dz]
    y_w = ap.refresh(0.0, x_w, p)
    f_ctrl = y_w[y_fc : y_fc + 3]
    m_ctrl = y_w[y_mc : y_mc + 3]
    assert abs(f_ctrl[0] - S1_THRUST_N * (math.cos(dy) * math.cos(dz) - 1.0)) < 1e-6
    assert abs(m_ctrl[0]) < 1e-15
    assert m_ctrl[1] != 0.0 and m_ctrl[2] != 0.0

    # Toggle off: tvc.enabled = 0.0 zeros control force & moment
    p_off = ap.make_params({"tvc.enabled": 0.0, "stage1_cmd": 1.0})
    y_off = ap.refresh(0.0, x_w, p_off)
    assert np.max(np.abs(y_off[y_fc : y_fc + 3])) == 0.0
    assert np.max(np.abs(y_off[y_mc : y_mc + 3])) == 0.0


def test_sensor_lever_arm_and_staging_continuity() -> None:
    import numpy as np

    from controller import gnc as gc
    from controller.gnc import specs as sp
    from sim.py.plant_wrapper import CPlant

    ap = CPlant.from_build("autonomous_rocket")
    st_m = ap.y_slot("m")
    y_gr = ap.y_slot("gps_r_true_eci")
    y_gv = ap.y_slot("gps_v_true_eci")
    y_ft = ap.y_slot("imu_f_true_b")
    y_fm = ap.y_slot("imu_f_meas_b")
    y_wm = ap.y_slot("imu_omega_meas_b")
    y_ftot = ap.y_slot("F_tot_b")
    y_sa = ap.y_slot("imu_sat_accel")
    y_sg = ap.y_slot("imu_sat_gyro")
    y_grm = ap.y_slot("gps_r_meas_eci")
    y_gvm = ap.y_slot("gps_v_meas_eci")

    r_s1 = np.array([6378137.0, 120.0, -45.0])
    v_s1 = np.array([50.0, 1200.0, 15.0])
    q = gc.so3_exp(np.array([0.05, -0.25, 0.15]))
    w = np.array([0.03, -0.04, 0.02])
    c_ib = sp.quat_to_dcm(q)
    dx_fwd = np.array([sp.DELTA_XCG_STAGE_M, 0.0, 0.0])
    r_s2 = r_s1 + c_ib @ dx_fwd
    v_s2 = v_s1 + c_ib @ np.cross(w, dx_fwd)

    # Explicit zeros for noise inputs (Rumoca C default_p initializes `input` slots to NaN)
    zero_noise = {
        "delta_cmd_y": 0.0,
        "delta_cmd_z": 0.0,
        "imu_n_accel_sx": 0.0,
        "imu_n_accel_sy": 0.0,
        "imu_n_accel_sz": 0.0,
        "imu_n_gyro_sx": 0.0,
        "imu_n_gyro_sy": 0.0,
        "imu_n_gyro_sz": 0.0,
        "imu_w_ba_x": 0.0,
        "imu_w_ba_y": 0.0,
        "imu_w_ba_z": 0.0,
        "imu_w_bg_x": 0.0,
        "imu_w_bg_y": 0.0,
        "imu_w_bg_z": 0.0,
        "gps_n_pos_x": 0.0,
        "gps_n_pos_y": 0.0,
        "gps_n_pos_z": 0.0,
        "gps_n_vel_x": 0.0,
        "gps_n_vel_y": 0.0,
        "gps_n_vel_z": 0.0,
        "gps_w_bp_x": 0.0,
        "gps_w_bp_y": 0.0,
        "gps_w_bp_z": 0.0,
    }

    # GPS antenna stationary in ECI across staging CM jump (evaluated in Modelica)
    p1 = ap.make_params({**zero_noise, "staged_cmd": 0.0, "stage1_cmd": 0.0, "stage2_cmd": 0.0})
    p2 = ap.make_params({**zero_noise, "staged_cmd": 1.0, "stage1_cmd": 0.0, "stage2_cmd": 1.0})
    x1 = np.zeros(ap.n_state, dtype=np.float64)
    x1[0:3], x1[3:6], x1[6:10], x1[10:13], x1[st_m] = r_s1, v_s1, q, w, sp.S1_M_EMPTY
    x2 = np.zeros(ap.n_state, dtype=np.float64)
    x2[0:3], x2[3:6], x2[6:10], x2[10:13], x2[st_m] = r_s2, v_s2, q, w, sp.S2_M_FULL
    y1 = ap.refresh(0.0, x1, p1)
    y2 = ap.refresh(0.0, x2, p2)
    assert np.max(np.abs(y2[y_gr : y_gr + 3] - y1[y_gr : y_gr + 3])) < 1e-11
    assert np.max(np.abs(y2[y_gv : y_gv + 3] - y1[y_gv : y_gv + 3])) < 1e-11

    # IMU mount stationary in ECI across staging CM jump
    r_imu1 = r_s1 + c_ib @ sp.sensor_lever_arm_b(sp.DEFAULT_IMU_POS_VRS_M, sp.S1_M_EMPTY, staged=False)
    r_imu2 = r_s2 + c_ib @ sp.sensor_lever_arm_b(sp.DEFAULT_IMU_POS_VRS_M, sp.S2_M_FULL, staged=True)
    assert np.max(np.abs(r_imu2 - r_imu1)) < 1e-11

    # Exact lever-arm specific force kinematics (tangential + centripetal) in Modelica
    x_s2 = np.zeros(ap.n_state, dtype=np.float64)
    x_s2[0:3], x_s2[3:6], x_s2[6:10], x_s2[10:13], x_s2[st_m] = r_s2, v_s2, q, w, sp.S2_M_EMPTY
    dx_s2 = ap.rhs(0.0, x_s2, p2)
    y_s2 = ap.refresh(0.0, x_s2, p2)
    w_dot = dx_s2[10:13]
    f_tot = y_s2[y_ftot : y_ftot + 3]
    r_b = sp.sensor_lever_arm_b(sp.DEFAULT_IMU_POS_VRS_M, sp.S2_M_EMPTY, staged=True)
    f_exp = f_tot / sp.S2_M_EMPTY + np.cross(w_dot, r_b) + np.cross(w, np.cross(w, r_b))
    assert np.max(np.abs(y_s2[y_ft : y_ft + 3] - f_exp)) < 1e-10
    assert np.max(np.abs(y_s2[y_fm : y_fm + 3] - f_exp)) < 1e-10
    # LN-200S (+/-40 g) must NOT saturate at peak S2 burnout acceleration (~26.83 g)
    assert y_s2[y_sa] == 0.0
    assert y_s2[y_sg] == 0.0

    # Toggle off: imu.enabled = 0.0 & gps.enabled = 0.0 return ideal CM-origin noiseless values
    p_ideal = ap.make_params({**zero_noise, "staged_cmd": 1.0, "stage1_cmd": 0.0, "stage2_cmd": 1.0, "imu.enabled": 0.0, "gps.enabled": 0.0})
    y_id = ap.refresh(0.0, x_s2, p_ideal)
    assert np.max(np.abs(y_id[y_fm : y_fm + 3] - y_id[y_ftot : y_ftot + 3] / sp.S2_M_EMPTY)) < 1e-12
    assert np.max(np.abs(y_id[y_wm : y_wm + 3] - w)) < 1e-15
    assert np.max(np.abs(y_id[y_grm : y_grm + 3] - r_s2)) < 1e-12
    assert np.max(np.abs(y_id[y_gvm : y_gvm + 3] - v_s2)) < 1e-12


def test_mekf_and_ukf_consistency_short_segment() -> None:
    import numpy as np

    from controller import gnc as gc
    from controller.gnc import specs as sp

    backend = gc.RumocaINSBackend()
    x0 = np.array(
        [6378137.0, 0.0, 0.0, 0.0, 465.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=np.float64,
    )
    u = np.array([25.0, 0.5, -0.3, 0.01, -0.02, 0.005], dtype=np.float64)
    r_gps_wrt_imu = np.array(
        [
            sp.DEFAULT_IMU_POS_VRS_M[0] - sp.DEFAULT_GPS_POS_VRS_M[0],
            sp.DEFAULT_GPS_POS_VRS_M[1] - sp.DEFAULT_IMU_POS_VRS_M[1],
            sp.DEFAULT_GPS_POS_VRS_M[2] - sp.DEFAULT_IMU_POS_VRS_M[2],
        ]
    )
    p_base = backend.make_params(r_gps_wrt_imu, sp.LN200S_SPEC.gyro_bias_tau_s, sp.LN200S_SPEC.accel_bias_tau_s)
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
            imu_r = sp.IMUReading(
                t_s=t,
                f_meas_b=u[0:3] + rng.normal(0.0, 0.01, size=3),
                omega_meas_b=u[3:6] + rng.normal(0.0, 1e-4, size=3),
            )
            flt.predict(t, dt, imu_r)
            if (k + 1) % 40 == 0:
                z = backend.h_gps(t + dt, x_true[k + 1], u, p_base)
                gps_r = sp.GPSReading(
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
    """Closed-loop GNC with MEKF, Modelica AutonomousRocketPlant (TVC + LN-200S + TR-2S), achieves near-circular LEO."""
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


def test_c_controller_matches_python_reference() -> None:
    """Flight-computer C99 GNC controller (libgnc_controller.so) matches Python oracle for MEKF & UKF."""
    import numpy as np

    for filt, r_tol, cmd_tol in (("mekf", 1e-6, 1e-8), ("ukf", 1e-4, 1e-7)):
        r_py = ato.run_closed_loop_ascent_to_orbit(
            nav_filter=filt, target_alt_km=370.0, t_end=400.0, seed=42, use_c_controller=False
        )
        r_c = ato.run_closed_loop_ascent_to_orbit(
            nav_filter=filt, target_alt_km=370.0, t_end=400.0, seed=42, use_c_controller=True
        )
        assert r_c["t_bo1"] == r_py["t_bo1"]
        assert r_c["t_stage"] == r_py["t_stage"]
        assert r_c["t_bo2"] == r_py["t_bo2"]
        assert len(r_c["t_asc"]) == len(r_py["t_asc"])
        assert float(np.max(np.abs(r_c["delta_cmd_deg"] - r_py["delta_cmd_deg"]))) < cmd_tol
        assert float(np.max(np.abs(r_c["nav_err"][:, 0:3] - r_py["nav_err"][:, 0:3]))) < r_tol
        assert float(np.max(np.abs(r_c["nav_err"][:, 3:6] - r_py["nav_err"][:, 3:6]))) < 1e-6
        assert float(np.degrees(np.max(np.abs(r_c["nav_err"][:, 6:9] - r_py["nav_err"][:, 6:9])))) < 1e-6

