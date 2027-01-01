within RocketModel.Plant;
model RocketPlant6DOF "Variable-mass 6-DoF rocket plant with compile-time TVC, throttle, IMU, GPS, slosh, and flex extensions"
  import Aero = RocketModel.Vehicle.Aero;
  import TVCActuator = RocketModel.Hardware.TVCActuator;
  import ThrottleActuator = RocketModel.Hardware.ThrottleActuator;
  import IMUSensor = RocketModel.Hardware.IMUSensor;
  import GPSSensor = RocketModel.Hardware.GPSSensor;
  import PropellantSlosh = RocketModel.Dynamics.PropellantSlosh;
  import FlexBody = RocketModel.Dynamics.FlexBody;

  // Replaceable vehicle parameter package (defaults to NESC Case 17 two-stage solid rocket)
  replaceable package Vehicle = RocketModel.Generated.VehicleNESC
    constrainedby RocketModel.Generated.VehicleBase;

  // Defaults = NESC Case 17 initial conditions in SI
  extends RigidBodyBase6DOF(
    v_start = {0.1, Constants.omega_e * Constants.re, 0.0},
    omega_start = {0.0, -Constants.omega_e, 0.0});

  // Compile-time structural switches (all default false -> minimal 14-state, 9-input NESC plant)
  parameter Boolean enable_tvc = false "Include 2-state TVC actuator submodel at compile time";
  parameter Boolean enable_throttle = false "Include 1-state liquid-engine throttle actuator at compile time";
  parameter Boolean enable_imu = false "Include 6-state LN-200S IMU submodel at compile time";
  parameter Boolean enable_gps = false "Include 3-state TR-2S GPS submodel at compile time";
  parameter Boolean enable_slosh = false "Include 8-state Dodge 2-tank propellant slosh submodel at compile time";
  parameter Boolean enable_flex = false "Include 8-state 2-mode flexible bending submodel at compile time";

  // Rocket-specific parameters (keep use_smooth_aero last for CasADi/JAX index stability)
  parameter Real m_start = Vehicle.s1_m_full "Initial active vehicle mass [kg]";
  parameter Real k_jet = Vehicle.k_jet "Exhaust angular-momentum loss fraction (0.5 per NESC Case 17)";
  parameter Real use_smooth_aero = 0.0 "0 = exact NESC tables, 1 = smooth C-inf surrogate";

  // Compile-time conditional submodels
  TVCActuator tvc(
    cutoff_hz = Vehicle.tvc_cutoff_hz,
    max_gimbal_deg = Vehicle.tvc_max_gimbal_deg,
    cone_clamp = Vehicle.tvc_cone_clamp,
    x_noz_s1 = Vehicle.s1_x_noz_vrs_m,
    x_noz_s2 = Vehicle.s2_x_noz_vrs_m) if enable_tvc;
  ThrottleActuator throttle(
    min_throttle = Vehicle.throttle_min,
    tau_s = Vehicle.throttle_tau_s) if enable_throttle;
  IMUSensor imu(
    pos_vrs_m = Vehicle.imu_pos_vrs_m,
    accel_bias_tau_s = Vehicle.imu_accel_bias_tau_s,
    gyro_bias_tau_s = Vehicle.imu_gyro_bias_tau_s,
    accel_range_mps2 = Vehicle.imu_accel_range_g * Constants.g0_us76,
    gyro_range_rad_s = Vehicle.imu_gyro_range_deg_s * Constants.deg2rad) if enable_imu;
  GPSSensor gps(
    pos_vrs_m = Vehicle.gps_pos_vrs_m,
    pos_bias_tau_s = Vehicle.gps_pos_bias_tau_s) if enable_gps;
  PropellantSlosh slosh(
    xi1 = Vehicle.slosh_xi1,
    tank_radius_m = Vehicle.slosh_tank_radius_m,
    a_x_min_mps2 = Vehicle.slosh_ax_min_mps2,
    of_ratio = Vehicle.slosh_of_ratio,
    rho_lox = Vehicle.slosh_rho_lox,
    rho_rp1 = Vehicle.slosh_rho_rp1,
    s1_m_full = Vehicle.s1_m_full,
    s1_m_empty = Vehicle.s1_m_empty,
    s2_m_full = Vehicle.s2_m_full,
    s2_m_empty = Vehicle.s2_m_empty,
    s1_lox_x_bot = Vehicle.slosh_s1_lox_x_bot,
    s1_rp1_x_bot = Vehicle.slosh_s1_rp1_x_bot,
    s2_lox_x_bot = Vehicle.slosh_s2_lox_x_bot,
    s2_rp1_x_bot = Vehicle.slosh_s2_rp1_x_bot,
    s1_lox_zeta = Vehicle.slosh_s1_lox_zeta,
    s1_rp1_zeta = Vehicle.slosh_s1_rp1_zeta,
    s2_lox_zeta = Vehicle.slosh_s2_lox_zeta,
    s2_rp1_zeta = Vehicle.slosh_s2_rp1_zeta) if enable_slosh;
  FlexBody flex(
    gen_mass_frac = Vehicle.flex_gen_mass_frac,
    s1_m_full = Vehicle.s1_m_full,
    s1_m_empty = Vehicle.s1_m_empty,
    s2_m_full = Vehicle.s2_m_full,
    s2_m_empty = Vehicle.s2_m_empty,
    s1_f1_full_hz = Vehicle.flex_s1_f1_full_hz,
    s1_f1_empty_hz = Vehicle.flex_s1_f1_empty_hz,
    s1_zeta1 = Vehicle.flex_s1_zeta1,
    s1_f2_full_hz = Vehicle.flex_s1_f2_full_hz,
    s1_f2_empty_hz = Vehicle.flex_s1_f2_empty_hz,
    s1_zeta2 = Vehicle.flex_s1_zeta2,
    s1_phi1_imu = Vehicle.flex_s1_phi1_imu,
    s1_phi1_cp = Vehicle.flex_s1_phi1_cp,
    s1_phi1_lox = Vehicle.flex_s1_phi1_lox,
    s1_phi1_rp1 = Vehicle.flex_s1_phi1_rp1,
    s1_phi1_noz = Vehicle.flex_s1_phi1_noz,
    s1_sig1_imu = Vehicle.flex_s1_sig1_imu,
    s1_sig1_noz = Vehicle.flex_s1_sig1_noz,
    s1_phi2_imu = Vehicle.flex_s1_phi2_imu,
    s1_phi2_cp = Vehicle.flex_s1_phi2_cp,
    s1_phi2_lox = Vehicle.flex_s1_phi2_lox,
    s1_phi2_rp1 = Vehicle.flex_s1_phi2_rp1,
    s1_phi2_noz = Vehicle.flex_s1_phi2_noz,
    s1_sig2_imu = Vehicle.flex_s1_sig2_imu,
    s1_sig2_noz = Vehicle.flex_s1_sig2_noz,
    s2_f1_full_hz = Vehicle.flex_s2_f1_full_hz,
    s2_f1_empty_hz = Vehicle.flex_s2_f1_empty_hz,
    s2_zeta1 = Vehicle.flex_s2_zeta1,
    s2_f2_full_hz = Vehicle.flex_s2_f2_full_hz,
    s2_f2_empty_hz = Vehicle.flex_s2_f2_empty_hz,
    s2_zeta2 = Vehicle.flex_s2_zeta2,
    s2_phi1_imu = Vehicle.flex_s2_phi1_imu,
    s2_phi1_cp = Vehicle.flex_s2_phi1_cp,
    s2_phi1_lox = Vehicle.flex_s2_phi1_lox,
    s2_phi1_rp1 = Vehicle.flex_s2_phi1_rp1,
    s2_phi1_noz = Vehicle.flex_s2_phi1_noz,
    s2_sig1_imu = Vehicle.flex_s2_sig1_imu,
    s2_sig1_noz = Vehicle.flex_s2_sig1_noz,
    s2_phi2_imu = Vehicle.flex_s2_phi2_imu,
    s2_phi2_cp = Vehicle.flex_s2_phi2_cp,
    s2_phi2_lox = Vehicle.flex_s2_phi2_lox,
    s2_phi2_rp1 = Vehicle.flex_s2_phi2_rp1,
    s2_phi2_noz = Vehicle.flex_s2_phi2_noz,
    s2_sig2_imu = Vehicle.flex_s2_sig2_imu,
    s2_sig2_noz = Vehicle.flex_s2_sig2_noz) if enable_flex;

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

  // TVC & throttle command inputs (conditional)
  input Real delta_cmd_y = 0.0 if enable_tvc "Commanded TVC pitch gimbal angle [rad]";
  input Real delta_cmd_z = 0.0 if enable_tvc "Commanded TVC yaw gimbal angle [rad]";
  input Real throttle_cmd = 1.0 if enable_throttle "Commanded liquid-engine throttle fraction [0..1]";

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

  // Conditional hardware & dynamics telemetry outputs
  output Real x_cm_vrs_m if (enable_tvc or enable_imu or enable_gps or enable_slosh or enable_flex) "Clamped longitudinal CM station aft of nose [m] (VRS +X aft)";
  output Real throttle_eff_out if enable_throttle "Achieved effective liquid-engine throttle fraction [0..1]";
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
  output Real slosh_m_lox if enable_slosh "Active LOX slosh mass [kg]";
  output Real slosh_m_rp1 if enable_slosh "Active RP-1 slosh mass [kg]";
  output Real slosh_omega_lox if enable_slosh "Active LOX 1st slosh frequency [rad/s]";
  output Real slosh_omega_rp1 if enable_slosh "Active RP-1 1st slosh frequency [rad/s]";
  output Real flex_f1_hz if enable_flex "Active Mode 1 bending frequency [Hz]";
  output Real flex_f2_hz if enable_flex "Active Mode 2 bending frequency [Hz]";
  output Real flex_w_nose[2] if enable_flex "Nose-tip bending deflection {y, z} [m]";

protected
  Real ang[3];
  Real thr_eff;
  Real mdot_s1_nom; Real mdot_s2_nom;
  Real T1_eff; Real T2_eff;
  Real mdot_pos;
  Real f1_m; Real f2_m;
  Real ixx1; Real iyy1; Real ixx2; Real iyy2;
  Real dm1; Real dm2;
  Real xcg1; Real xcg2;
  Real Jdot_diag[3];
  Real F_ctrl_eff[3];
  Real M_ctrl_eff[3];
  Real M_flex_tvc[2];
  Real M_slosh_lat[2];
  Real F_slosh_lat[2];
  Real F_ext_lat[2];
  Real F_x_tot;
  Real a_x_raw;
  Real m_0_eff;
  Real I_0_yy_eff;
  Real lat_scale;
  Real M_tot_b[3];
  Real jet_term[3];
  Real theta_noz_f[2];
  Real f1_cm if (enable_tvc or enable_imu or enable_gps or enable_slosh or enable_flex);
  Real f2_cm if (enable_tvc or enable_imu or enable_gps or enable_slosh or enable_flex);
  Real xcg1_cm if (enable_tvc or enable_imu or enable_gps or enable_slosh or enable_flex);
  Real xcg2_cm if (enable_tvc or enable_imu or enable_gps or enable_slosh or enable_flex);
  Real omega_dot_calc[3] if enable_imu;
  Real domega_flex_imu[3] if enable_imu;
  Real df_flex_imu[3] if enable_imu;
  Real gyro_0_y if enable_slosh;
  Real gyro_0_z if enable_slosh;

equation
  // Aero angles
  ang = Aero.aeroAnglesDeg(v_rel_b);
  alpha_deg = ang[1];
  beta_deg = ang[2];

  // Throttle actuator (pass-through 1.0 when compiled out)
  if enable_throttle then
    throttle.throttle_cmd = throttle_cmd;
    throttle.engine_on = min(max(stage1_cmd + stage2_cmd, 0.0), 1.0);
    thr_eff = throttle.throttle_eff;
    throttle_eff_out = thr_eff;
  end if;
  if not enable_throttle then
    thr_eff = 1.0;
  end if;

  // Propulsion (includes optional nozzle exit pressure loss for liquid Stage 1)
  mdot_s1_nom = Vehicle.s1_thrust_n / (Vehicle.s1_isp_s * Constants.g0_prop);
  mdot_s2_nom = Vehicle.s2_thrust_n / (Vehicle.s2_isp_s * Constants.g0_prop);
  T1_eff = max(thr_eff * Vehicle.s1_thrust_n - Vehicle.s1_nozzle_area_m2 * P_Pa, 0.0);
  T2_eff = max(thr_eff * Vehicle.s2_thrust_n - Vehicle.s2_nozzle_area_m2 * P_Pa, 0.0);
  F_thrust_x = T1_eff * stage1_cmd + T2_eff * stage2_cmd;
  mdot_pos = thr_eff * (mdot_s1_nom * stage1_cmd + mdot_s2_nom * stage2_cmd);

  // Variable mass properties (driven by replaceable Vehicle package)
  dm1 = Vehicle.s1_m_full - Vehicle.s1_m_empty;
  dm2 = Vehicle.s2_m_full - Vehicle.s2_m_empty;
  f1_m = (m - Vehicle.s1_m_empty) / dm1;
  f2_m = (m - Vehicle.s2_m_empty) / dm2;
  ixx1 = Vehicle.s1_ixx_empty + (Vehicle.s1_ixx_full - Vehicle.s1_ixx_empty) * f1_m;
  iyy1 = Vehicle.s1_iyy_empty + (Vehicle.s1_iyy_full - Vehicle.s1_iyy_empty) * f1_m;
  ixx2 = Vehicle.s2_ixx_empty + (Vehicle.s2_ixx_full - Vehicle.s2_ixx_empty) * f2_m;
  iyy2 = Vehicle.s2_iyy_empty + (Vehicle.s2_iyy_full - Vehicle.s2_iyy_empty) * f2_m;
  J_diag = {
    if noEvent(staged_cmd > 0.5) then ixx2 else ixx1,
    if noEvent(staged_cmd > 0.5) then iyy2 else iyy1,
    if noEvent(staged_cmd > 0.5) then iyy2 else iyy1
  };
  Jdot_diag = {
    -mdot_pos * (if noEvent(staged_cmd > 0.5) then (Vehicle.s2_ixx_full - Vehicle.s2_ixx_empty) / dm2 else (Vehicle.s1_ixx_full - Vehicle.s1_ixx_empty) / dm1),
    -mdot_pos * (if noEvent(staged_cmd > 0.5) then (Vehicle.s2_iyy_full - Vehicle.s2_iyy_empty) / dm2 else (Vehicle.s1_iyy_full - Vehicle.s1_iyy_empty) / dm1),
    -mdot_pos * (if noEvent(staged_cmd > 0.5) then (Vehicle.s2_iyy_full - Vehicle.s2_iyy_empty) / dm2 else (Vehicle.s1_iyy_full - Vehicle.s1_iyy_empty) / dm1)
  };
  xcg1 = Vehicle.s1_xcg_empty + (Vehicle.s1_xcg_full - Vehicle.s1_xcg_empty) * f1_m;
  xcg2 = Vehicle.s2_xcg_empty + (Vehicle.s2_xcg_full - Vehicle.s2_xcg_empty) * f2_m;
  dxcg_fwd = if noEvent(staged_cmd > 0.5) then Vehicle.s2_xmrc - xcg2 else Vehicle.s1_xmrc - xcg1;

  // Clamped VRS CM station (only compiled when hardware/dynamics extensions need lever arms)
  if enable_tvc or enable_imu or enable_gps or enable_slosh or enable_flex then
    f1_cm = min(max((m - Vehicle.s1_m_empty) / dm1, 0.0), 1.0);
    f2_cm = min(max((m - Vehicle.s2_m_empty) / dm2, 0.0), 1.0);
    xcg1_cm = Vehicle.s1_xcg_empty + (Vehicle.s1_xcg_full - Vehicle.s1_xcg_empty) * f1_cm;
    xcg2_cm = Vehicle.s2_xcg_empty + (Vehicle.s2_xcg_full - Vehicle.s2_xcg_empty) * f2_cm;
    x_cm_vrs_m = if noEvent(staged_cmd > 0.5) then xcg2_cm else xcg1_cm;
  end if;

  // Flex nozzle slope & thrust offset moment (zero when compiled out)
  if enable_flex then
    theta_noz_f[1] = flex.theta_noz_flex[1];
    theta_noz_f[2] = flex.theta_noz_flex[2];
    M_flex_tvc[1] = flex.M_flex_tvc_b[1];
    M_flex_tvc[2] = flex.M_flex_tvc_b[2];
  end if;
  if not enable_flex then
    theta_noz_f[1] = 0.0;
    theta_noz_f[2] = 0.0;
    M_flex_tvc[1] = 0.0;
    M_flex_tvc[2] = 0.0;
  end if;

  // TVC actuator vs ideal external wrench (scalar element-wise for Rumoca c-ode/AD compatibility)
  if enable_tvc then
    tvc.delta_cmd[1] = delta_cmd_y;
    tvc.delta_cmd[2] = delta_cmd_z;
    tvc.thrust_n = F_thrust_x;
    tvc.x_cm = x_cm_vrs_m;
    tvc.staged_cmd = staged_cmd;
    tvc.theta_noz_flex[1] = theta_noz_f[1];
    tvc.theta_noz_flex[2] = theta_noz_f[2];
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
  end if;
  if not enable_tvc then
    F_ctrl_eff[1] = F_ctrl_bx;
    F_ctrl_eff[2] = F_ctrl_by;
    F_ctrl_eff[3] = F_ctrl_bz;
    M_ctrl_eff[1] = M_ctrl_bx;
    M_ctrl_eff[2] = M_ctrl_by;
    M_ctrl_eff[3] = M_ctrl_bz;
  end if;

  // Aerodynamics (NESC tabular or TwoStageLV slender-body axisymmetric)
  if Vehicle.use_slender_aero then
    F_aero_b = Aero.slenderForceBody(
      v_rel_b, qbar_Pa, mach,
      Vehicle.aero_s_ref_m2, Vehicle.aero_cn_alpha_rad,
      Vehicle.aero_cd0_sub, Vehicle.aero_cd0_trans_amp);
    M_aero_cm_b = Aero.slenderMomentCmBody(F_aero_b, x_cm_vrs_m, Vehicle.aero_x_cp_vrs_m);
  else
    F_aero_b = Aero.aeroForceBody(v_rel_b, qbar_Pa, use_smooth_aero);
    M_aero_cm_b = Aero.aeroMomentCmBody(v_rel_b, qbar_Pa, F_aero_b, dxcg_fwd, use_smooth_aero);
  end if;

  // Jet damping: J*omega_dot = M - omega x (J*omega) - (1 - k_jet)*Jdot*omega
  jet_term = {
    (1.0 - k_jet) * Jdot_diag[1] * omega_b[1],
    (1.0 - k_jet) * Jdot_diag[2] * omega_b[2],
    (1.0 - k_jet) * Jdot_diag[3] * omega_b[3]
  };
  F_x_tot = F_thrust_x + F_aero_b[1] + F_ctrl_eff[1];
  F_ext_lat[1] = F_aero_b[2] + F_ctrl_eff[2];
  F_ext_lat[2] = F_aero_b[3] + F_ctrl_eff[3];
  a_x_raw = F_x_tot / m;

  // Slosh & flex coupled dynamics (strictly acyclic -> zero algebraic loops)
  if enable_slosh then
    slosh.mass_kg = m;
    slosh.staged_cmd = staged_cmd;
    slosh.x_cm_vrs_m = x_cm_vrs_m;
    slosh.a_x_mps2 = a_x_raw;
    slosh.F_ext_lat_b[1] = F_ext_lat[1];
    slosh.F_ext_lat_b[2] = F_ext_lat[2];
    slosh.I_yy_tot = J_diag[2];
    gyro_0_y = (J_diag[1] - slosh.I_0_yy) * omega_b[3] * omega_b[1];
    gyro_0_z = (slosh.I_0_yy - J_diag[1]) * omega_b[1] * omega_b[2];
    slosh.rhs_omega_lat[1] = M_aero_cm_b[2] + M_ctrl_eff[2] + M_flex_tvc[1] - jet_term[2] - gyro_0_y;
    slosh.rhs_omega_lat[2] = M_aero_cm_b[3] + M_ctrl_eff[3] + M_flex_tvc[2] - jet_term[3] - gyro_0_z;
    F_slosh_lat[1] = slosh.F_s_tot_b[1];
    F_slosh_lat[2] = slosh.F_s_tot_b[2];
    M_slosh_lat[1] = slosh.M_s_tot_b[1];
    M_slosh_lat[2] = slosh.M_s_tot_b[2];
    m_0_eff = slosh.m_0;
    I_0_yy_eff = slosh.I_0_yy;
    slosh_m_lox = slosh.m_s1;
    slosh_m_rp1 = slosh.m_s2;
    slosh_omega_lox = slosh.omega_s1;
    slosh_omega_rp1 = slosh.omega_s2;
  end if;
  if not enable_slosh then
    F_slosh_lat[1] = 0.0;
    F_slosh_lat[2] = 0.0;
    M_slosh_lat[1] = 0.0;
    M_slosh_lat[2] = 0.0;
    m_0_eff = m;
    I_0_yy_eff = J_diag[2];
  end if;

  if enable_flex then
    flex.mass_kg = m;
    flex.staged_cmd = staged_cmd;
    flex.thrust_n = F_thrust_x;
    flex.a_x_mps2 = a_x_raw;
    flex.F_tvc_lat[1] = F_ctrl_eff[2];
    flex.F_tvc_lat[2] = F_ctrl_eff[3];
    flex.F_aero_lat[1] = F_aero_b[2];
    flex.F_aero_lat[2] = F_aero_b[3];
    flex_f1_hz = flex.f1_hz;
    flex_f2_hz = flex.f2_hz;
    flex_w_nose[1] = flex.w_nose[1];
    flex_w_nose[2] = flex.w_nose[2];
  end if;
  if enable_flex and enable_slosh then
    flex.F_slosh_lox[1] = slosh.F_s1_b[1];
    flex.F_slosh_lox[2] = slosh.F_s1_b[2];
    flex.F_slosh_rp1[1] = slosh.F_s2_b[1];
    flex.F_slosh_rp1[2] = slosh.F_s2_b[2];
    slosh.ddot_flex_lox[1] = flex.ddot_flex_lox[1];
    slosh.ddot_flex_lox[2] = flex.ddot_flex_lox[2];
    slosh.ddot_flex_rp1[1] = flex.ddot_flex_rp1[1];
    slosh.ddot_flex_rp1[2] = flex.ddot_flex_rp1[2];
  end if;
  if enable_flex and (not enable_slosh) then
    flex.F_slosh_lox[1] = 0.0;
    flex.F_slosh_lox[2] = 0.0;
    flex.F_slosh_rp1[1] = 0.0;
    flex.F_slosh_rp1[2] = 0.0;
  end if;
  if (not enable_flex) and enable_slosh then
    slosh.ddot_flex_lox[1] = 0.0;
    slosh.ddot_flex_lox[2] = 0.0;
    slosh.ddot_flex_rp1[1] = 0.0;
    slosh.ddot_flex_rp1[2] = 0.0;
  end if;

  M_tot_b = {
    M_aero_cm_b[1] + M_ctrl_eff[1],
    M_aero_cm_b[2] + M_ctrl_eff[2] + M_flex_tvc[1] + M_slosh_lat[1],
    M_aero_cm_b[3] + M_ctrl_eff[3] + M_flex_tvc[2] + M_slosh_lat[2]
  };

  // Bind RigidBodyBase6DOF extension hooks (scale lateral force by m/m_0 when slosh active)
  lat_scale = m / m_0_eff;
  mass_inst = m;
  J_body = {J_diag[1], I_0_yy_eff, I_0_yy_eff};
  F_tot_b = {
    F_x_tot,
    lat_scale * (F_ext_lat[1] + F_slosh_lat[1]),
    lat_scale * (F_ext_lat[2] + F_slosh_lat[2])
  };
  M_net_b = {M_tot_b[1] - jet_term[1], M_tot_b[2] - jet_term[2], M_tot_b[3] - jet_term[3]};

  // Mass depletion ODE
  der(m) = -mdot_pos;

  // IMU sensor wiring (matches CoreRigidBody6DOF diagonal inertia solve + optional flex coupling)
  if enable_imu and enable_flex then
    domega_flex_imu[1] = flex.domega_imu_b[1];
    domega_flex_imu[2] = flex.domega_imu_b[2];
    domega_flex_imu[3] = flex.domega_imu_b[3];
    df_flex_imu[1] = flex.df_imu_b[1];
    df_flex_imu[2] = flex.df_imu_b[2];
    df_flex_imu[3] = flex.df_imu_b[3];
  end if;
  if enable_imu and (not enable_flex) then
    domega_flex_imu[1] = 0.0;
    domega_flex_imu[2] = 0.0;
    domega_flex_imu[3] = 0.0;
    df_flex_imu[1] = 0.0;
    df_flex_imu[2] = 0.0;
    df_flex_imu[3] = 0.0;
  end if;
  if enable_imu then
    omega_dot_calc[1] = rhs_omega[1] / J_body[1];
    omega_dot_calc[2] = rhs_omega[2] / J_body[2];
    omega_dot_calc[3] = rhs_omega[3] / J_body[3];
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
    imu.domega_flex_b[1] = domega_flex_imu[1];
    imu.domega_flex_b[2] = domega_flex_imu[2];
    imu.domega_flex_b[3] = domega_flex_imu[3];
    imu.df_flex_b[1] = df_flex_imu[1];
    imu.df_flex_b[2] = df_flex_imu[2];
    imu.df_flex_b[3] = df_flex_imu[3];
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
