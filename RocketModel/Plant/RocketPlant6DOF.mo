within RocketModel.Plant;
model RocketPlant6DOF "Variable-mass 6-DoF rocket plant with compile-time TVC, IMU, and GPS extensions"
  import Prop = RocketModel.Vehicle.Propulsion;
  import MassProp = RocketModel.Vehicle.MassProperties;
  import Aero = RocketModel.Vehicle.Aero;
  import TVCActuator = RocketModel.Hardware.TVCActuator;
  import IMUSensor = RocketModel.Hardware.IMUSensor;
  import GPSSensor = RocketModel.Hardware.GPSSensor;
  import VehicleNESC = RocketModel.Generated.VehicleNESC;

  // Defaults = NESC Case 17 initial conditions in SI
  extends RigidBodyBase6DOF(
    v_start = {0.1, Constants.omega_e * Constants.re, 0.0},
    omega_start = {0.0, -Constants.omega_e, 0.0});

  // Compile-time structural switches (default false -> minimal 14-state, 9-input NESC plant)
  parameter Boolean enable_tvc = false "Include 2-state TVC actuator submodel at compile time";
  parameter Boolean enable_imu = false "Include 6-state LN-200S IMU submodel at compile time";
  parameter Boolean enable_gps = false "Include 3-state TR-2S GPS submodel at compile time";

  // Rocket-specific parameters (keep use_smooth_aero last for CasADi/JAX index stability)
  parameter Real m_start = VehicleNESC.s1_m_full "Initial active vehicle mass [kg]";
  parameter Real k_jet = VehicleNESC.k_jet "Exhaust angular-momentum loss fraction (0.5 per NESC Case 17)";
  parameter Real use_smooth_aero = 0.0 "0 = exact NESC tables, 1 = smooth C-inf surrogate";

  // Compile-time conditional high-fidelity hardware extensions (parameters exposed as tvc.*, imu.*, gps.*)
  TVCActuator tvc if enable_tvc;
  IMUSensor imu if enable_imu;
  GPSSensor gps if enable_gps;

  // Common staging command inputs
  input Real stage1_cmd = 0.0 "Stage 1 firing flag [0..1]";
  input Real stage2_cmd = 0.0 "Stage 2 firing flag [0..1]";
  input Real staged_cmd = 0.0 "0 = Stage 1 attached, 1 = Stage 1 jettisoned";

  // External wrench inputs (present only when TVC actuator is compiled out)
  input Real F_ctrl_bx = 0.0 if not enable_tvc "Ideal external control force X in body frame [N]";
  input Real F_ctrl_by = 0.0 if not enable_tvc "Ideal external control force Y in body frame [N]";
  input Real F_ctrl_bz = 0.0 if not enable_tvc "Ideal external control force Z in body frame [N]";
  input Real M_ctrl_bx = 0.0 if not enable_tvc "Ideal external control moment L in body frame [N*m]";
  input Real M_ctrl_by = 0.0 if not enable_tvc "Ideal external control moment M in body frame [N*m]";
  input Real M_ctrl_bz = 0.0 if not enable_tvc "Ideal external control moment N in body frame [N*m]";

  // TVC command inputs (present only when TVC actuator is compiled in)
  input Real delta_cmd_y = 0.0 if enable_tvc "Commanded TVC pitch gimbal angle [rad]";
  input Real delta_cmd_z = 0.0 if enable_tvc "Commanded TVC yaw gimbal angle [rad]";

  // IMU stochastic noise inputs (present only when IMU is compiled in)
  input Real imu_n_accel_sx = 0.0 if enable_imu "IMU accel white noise X (sensor frame) [m/s^2]";
  input Real imu_n_accel_sy = 0.0 if enable_imu "IMU accel white noise Y (sensor frame) [m/s^2]";
  input Real imu_n_accel_sz = 0.0 if enable_imu "IMU accel white noise Z (sensor frame) [m/s^2]";
  input Real imu_n_gyro_sx = 0.0 if enable_imu "IMU gyro white noise X (sensor frame) [rad/s]";
  input Real imu_n_gyro_sy = 0.0 if enable_imu "IMU gyro white noise Y (sensor frame) [rad/s]";
  input Real imu_n_gyro_sz = 0.0 if enable_imu "IMU gyro white noise Z (sensor frame) [rad/s]";
  input Real imu_w_ba_x = 0.0 if enable_imu "IMU accel bias Gauss-Markov drive X [m/s^3]";
  input Real imu_w_ba_y = 0.0 if enable_imu "IMU accel bias Gauss-Markov drive Y [m/s^3]";
  input Real imu_w_ba_z = 0.0 if enable_imu "IMU accel bias Gauss-Markov drive Z [m/s^3]";
  input Real imu_w_bg_x = 0.0 if enable_imu "IMU gyro bias Gauss-Markov drive X [rad/s^2]";
  input Real imu_w_bg_y = 0.0 if enable_imu "IMU gyro bias Gauss-Markov drive Y [rad/s^2]";
  input Real imu_w_bg_z = 0.0 if enable_imu "IMU gyro bias Gauss-Markov drive Z [rad/s^2]";

  // GPS stochastic noise inputs (present only when GPS is compiled in)
  input Real gps_n_pos_x = 0.0 if enable_gps "GPS position white noise X (ECI) [m]";
  input Real gps_n_pos_y = 0.0 if enable_gps "GPS position white noise Y (ECI) [m]";
  input Real gps_n_pos_z = 0.0 if enable_gps "GPS position white noise Z (ECI) [m]";
  input Real gps_n_vel_x = 0.0 if enable_gps "GPS velocity white noise X (ECI) [m/s]";
  input Real gps_n_vel_y = 0.0 if enable_gps "GPS velocity white noise Y (ECI) [m/s]";
  input Real gps_n_vel_z = 0.0 if enable_gps "GPS velocity white noise Z (ECI) [m/s]";
  input Real gps_w_bp_x = 0.0 if enable_gps "GPS position bias Gauss-Markov drive X (ECI) [m/s]";
  input Real gps_w_bp_y = 0.0 if enable_gps "GPS position bias Gauss-Markov drive Y (ECI) [m/s]";
  input Real gps_w_bp_z = 0.0 if enable_gps "GPS position bias Gauss-Markov drive Z (ECI) [m/s]";

  // 14th continuous state (slot 13): active vehicle mass
  Real m(start = m_start, fixed = true) "Active vehicle mass [kg]";

  // Rocket-specific telemetry outputs (SI units)
  output Real alpha_deg "Angle of attack [deg]";
  output Real beta_deg "Sideslip angle [deg]";
  output Real M_aero_cm_b[3] "Aerodynamic body moment about CM [N*m]";
  output Real F_thrust_x "Axial thrust force [N]";
  output Real J_diag[3] "Principal moments of inertia [kg*m^2]";
  output Real dxcg_fwd "CM offset forward of MRC [m]";

  // Conditional hardware telemetry & sensor outputs
  output Real x_cm_vrs_m if (enable_tvc or enable_imu or enable_gps) "Clamped longitudinal CM station aft of nose [m] (VRS +X aft)";
  output Real tvc_delta_eff[2] if enable_tvc "Effective achieved TVC gimbal angles [rad]";
  output Real tvc_F_ctrl_b[3] if enable_tvc "Incremental TVC force in body frame [N]";
  output Real tvc_M_ctrl_b[3] if enable_tvc "TVC control moment in body frame [N*m]";
  output Real imu_f_true_b[3] if enable_imu "True specific force at IMU mount (body frame) [m/s^2]";
  output Real imu_f_meas_b[3] if enable_imu "Measured specific force (body frame) [m/s^2]";
  output Real imu_omega_meas_b[3] if enable_imu "Measured angular rate (body frame) [rad/s]";
  output Real imu_sat_accel if enable_imu "1.0 if IMU accel saturated, else 0.0";
  output Real imu_sat_gyro if enable_imu "1.0 if IMU gyro saturated, else 0.0";
  output Real imu_b_g_total[3] if enable_imu "Total gyro bias (turn-on + drift) [rad/s]";
  output Real imu_b_a_total[3] if enable_imu "Total accel bias (turn-on + drift) [m/s^2]";
  output Real gps_r_true_eci[3] if enable_gps "True GPS antenna ECI position [m]";
  output Real gps_v_true_eci[3] if enable_gps "True GPS antenna ECI velocity [m/s]";
  output Real gps_r_meas_eci[3] if enable_gps "Measured GPS antenna ECI position [m]";
  output Real gps_v_meas_eci[3] if enable_gps "Measured GPS antenna ECI velocity [m/s]";

protected
  Real ang[3];
  Real mdot_pos;
  Real Jdot_diag[3];
  Real F_ctrl_eff[3];
  Real M_ctrl_eff[3];
  Real M_tot_b[3];
  Real jet_term[3];
  Real f1_cm if (enable_tvc or enable_imu or enable_gps);
  Real f2_cm if (enable_tvc or enable_imu or enable_gps);
  Real xcg1_cm if (enable_tvc or enable_imu or enable_gps);
  Real xcg2_cm if (enable_tvc or enable_imu or enable_gps);
  Real omega_dot_calc[3] if enable_imu;

equation
  // Aero angles
  ang = Aero.aeroAnglesDeg(v_rel_b);
  alpha_deg = ang[1];
  beta_deg = ang[2];

  // Propulsion & variable mass properties
  F_thrust_x = Prop.thrustX(stage1_cmd, stage2_cmd);
  mdot_pos = Prop.massFlowRate(stage1_cmd, stage2_cmd);
  J_diag = MassProp.inertiaDiag(m, staged_cmd);
  Jdot_diag = MassProp.inertiaRateDiag(m, staged_cmd, mdot_pos);
  dxcg_fwd = MassProp.cmWrtMrcX(m, staged_cmd);

  // Clamped VRS CM station (only compiled when hardware extensions need lever arms)
  if enable_tvc or enable_imu or enable_gps then
    f1_cm = min(max((m - MassProp.s1_m_empty) / (MassProp.s1_m_full - MassProp.s1_m_empty), 0.0), 1.0);
    f2_cm = min(max((m - MassProp.s2_m_empty) / (MassProp.s2_m_full - MassProp.s2_m_empty), 0.0), 1.0);
    xcg1_cm = MassProp.s1_xcg_empty + (MassProp.s1_xcg_full - MassProp.s1_xcg_empty) * f1_cm;
    xcg2_cm = MassProp.s2_xcg_empty + (MassProp.s2_xcg_full - MassProp.s2_xcg_empty) * f2_cm;
    x_cm_vrs_m = if noEvent(staged_cmd > 0.5) then xcg2_cm else xcg1_cm;
  end if;

  // TVC actuator vs ideal external wrench (scalar element-wise for Rumoca c-ode/AD compatibility)
  if enable_tvc then
    tvc.delta_cmd[1] = delta_cmd_y;
    tvc.delta_cmd[2] = delta_cmd_z;
    tvc.thrust_n = F_thrust_x;
    tvc.x_cm = x_cm_vrs_m;
    tvc.staged_cmd = staged_cmd;
    tvc_delta_eff[1] = tvc.delta_eff[1];
    tvc_delta_eff[2] = tvc.delta_eff[2];
    tvc_F_ctrl_b[1] = tvc.F_ctrl_b[1];
    tvc_F_ctrl_b[2] = tvc.F_ctrl_b[2];
    tvc_F_ctrl_b[3] = tvc.F_ctrl_b[3];
    tvc_M_ctrl_b[1] = tvc.M_ctrl_b[1];
    tvc_M_ctrl_b[2] = tvc.M_ctrl_b[2];
    tvc_M_ctrl_b[3] = tvc.M_ctrl_b[3];
    F_ctrl_eff[1] = tvc.F_ctrl_b[1];
    F_ctrl_eff[2] = tvc.F_ctrl_b[2];
    F_ctrl_eff[3] = tvc.F_ctrl_b[3];
    M_ctrl_eff[1] = tvc.M_ctrl_b[1];
    M_ctrl_eff[2] = tvc.M_ctrl_b[2];
    M_ctrl_eff[3] = tvc.M_ctrl_b[3];
  else
    F_ctrl_eff[1] = F_ctrl_bx;
    F_ctrl_eff[2] = F_ctrl_by;
    F_ctrl_eff[3] = F_ctrl_bz;
    M_ctrl_eff[1] = M_ctrl_bx;
    M_ctrl_eff[2] = M_ctrl_by;
    M_ctrl_eff[3] = M_ctrl_bz;
  end if;

  // Aerodynamics transferred from MRC to CM
  F_aero_b = Aero.aeroForceBody(v_rel_b, qbar_Pa, use_smooth_aero);
  M_aero_cm_b = Aero.aeroMomentCmBody(v_rel_b, qbar_Pa, F_aero_b, dxcg_fwd, use_smooth_aero);

  // Jet damping: J*omega_dot = M - omega x (J*omega) - (1 - k_jet)*Jdot*omega
  M_tot_b = {M_aero_cm_b[1] + M_ctrl_eff[1], M_aero_cm_b[2] + M_ctrl_eff[2], M_aero_cm_b[3] + M_ctrl_eff[3]};
  jet_term = {
    (1.0 - k_jet) * Jdot_diag[1] * omega_b[1],
    (1.0 - k_jet) * Jdot_diag[2] * omega_b[2],
    (1.0 - k_jet) * Jdot_diag[3] * omega_b[3]
  };

  // Bind RigidBodyBase6DOF extension hooks
  mass_inst = m;
  J_body = J_diag;
  F_tot_b = {F_thrust_x + F_aero_b[1] + F_ctrl_eff[1], F_aero_b[2] + F_ctrl_eff[2], F_aero_b[3] + F_ctrl_eff[3]};
  M_net_b = {M_tot_b[1] - jet_term[1], M_tot_b[2] - jet_term[2], M_tot_b[3] - jet_term[3]};

  // Mass depletion ODE
  der(m) = -mdot_pos;

  // IMU sensor wiring (matches CoreRigidBody6DOF diagonal inertia solve)
  if enable_imu then
    omega_dot_calc[1] = rhs_omega[1] / J_diag[1];
    omega_dot_calc[2] = rhs_omega[2] / J_diag[2];
    omega_dot_calc[3] = rhs_omega[3] / J_diag[3];
    imu.F_tot_b[1] = F_tot_b[1];
    imu.F_tot_b[2] = F_tot_b[2];
    imu.F_tot_b[3] = F_tot_b[3];
    imu.mass_kg = m;
    imu.x_cm = x_cm_vrs_m;
    imu.omega_b[1] = omega_b[1];
    imu.omega_b[2] = omega_b[2];
    imu.omega_b[3] = omega_b[3];
    imu.omega_dot_b[1] = omega_dot_calc[1];
    imu.omega_dot_b[2] = omega_dot_calc[2];
    imu.omega_dot_b[3] = omega_dot_calc[3];
    imu.n_accel_s[1] = imu_n_accel_sx;
    imu.n_accel_s[2] = imu_n_accel_sy;
    imu.n_accel_s[3] = imu_n_accel_sz;
    imu.n_gyro_s[1] = imu_n_gyro_sx;
    imu.n_gyro_s[2] = imu_n_gyro_sy;
    imu.n_gyro_s[3] = imu_n_gyro_sz;
    imu.w_ba_s[1] = imu_w_ba_x;
    imu.w_ba_s[2] = imu_w_ba_y;
    imu.w_ba_s[3] = imu_w_ba_z;
    imu.w_bg_s[1] = imu_w_bg_x;
    imu.w_bg_s[2] = imu_w_bg_y;
    imu.w_bg_s[3] = imu_w_bg_z;
    imu_f_true_b[1] = imu.f_true_b[1];
    imu_f_true_b[2] = imu.f_true_b[2];
    imu_f_true_b[3] = imu.f_true_b[3];
    imu_f_meas_b[1] = imu.f_meas_b[1];
    imu_f_meas_b[2] = imu.f_meas_b[2];
    imu_f_meas_b[3] = imu.f_meas_b[3];
    imu_omega_meas_b[1] = imu.omega_meas_b[1];
    imu_omega_meas_b[2] = imu.omega_meas_b[2];
    imu_omega_meas_b[3] = imu.omega_meas_b[3];
    imu_sat_accel = imu.sat_accel;
    imu_sat_gyro = imu.sat_gyro;
    imu_b_g_total[1] = imu.b_g_total[1];
    imu_b_g_total[2] = imu.b_g_total[2];
    imu_b_g_total[3] = imu.b_g_total[3];
    imu_b_a_total[1] = imu.b_a_total[1];
    imu_b_a_total[2] = imu.b_a_total[2];
    imu_b_a_total[3] = imu.b_a_total[3];
  end if;

  // GPS receiver wiring
  if enable_gps then
    gps.r_cm_eci[1] = r_eci[1];
    gps.r_cm_eci[2] = r_eci[2];
    gps.r_cm_eci[3] = r_eci[3];
    gps.v_cm_eci[1] = v_eci[1];
    gps.v_cm_eci[2] = v_eci[2];
    gps.v_cm_eci[3] = v_eci[3];
    gps.C_ib[1, 1] = C_ib[1, 1]; gps.C_ib[1, 2] = C_ib[1, 2]; gps.C_ib[1, 3] = C_ib[1, 3];
    gps.C_ib[2, 1] = C_ib[2, 1]; gps.C_ib[2, 2] = C_ib[2, 2]; gps.C_ib[2, 3] = C_ib[2, 3];
    gps.C_ib[3, 1] = C_ib[3, 1]; gps.C_ib[3, 2] = C_ib[3, 2]; gps.C_ib[3, 3] = C_ib[3, 3];
    gps.omega_b[1] = omega_b[1];
    gps.omega_b[2] = omega_b[2];
    gps.omega_b[3] = omega_b[3];
    gps.x_cm = x_cm_vrs_m;
    gps.n_pos_eci[1] = gps_n_pos_x;
    gps.n_pos_eci[2] = gps_n_pos_y;
    gps.n_pos_eci[3] = gps_n_pos_z;
    gps.n_vel_eci[1] = gps_n_vel_x;
    gps.n_vel_eci[2] = gps_n_vel_y;
    gps.n_vel_eci[3] = gps_n_vel_z;
    gps.w_bp_eci[1] = gps_w_bp_x;
    gps.w_bp_eci[2] = gps_w_bp_y;
    gps.w_bp_eci[3] = gps_w_bp_z;
    gps_r_true_eci[1] = gps.r_true_eci[1];
    gps_r_true_eci[2] = gps.r_true_eci[2];
    gps_r_true_eci[3] = gps.r_true_eci[3];
    gps_v_true_eci[1] = gps.v_true_eci[1];
    gps_v_true_eci[2] = gps.v_true_eci[2];
    gps_v_true_eci[3] = gps.v_true_eci[3];
    gps_r_meas_eci[1] = gps.r_meas_eci[1];
    gps_r_meas_eci[2] = gps.r_meas_eci[2];
    gps_r_meas_eci[3] = gps.r_meas_eci[3];
    gps_v_meas_eci[1] = gps.v_meas_eci[1];
    gps_v_meas_eci[2] = gps.v_meas_eci[2];
    gps_v_meas_eci[3] = gps.v_meas_eci[3];
  end if;
end RocketPlant6DOF;
