within RocketSim.Plant;
model RocketPlant6DOF "Minimal 14-state variable-mass 6-DoF rocket plant in ECI (no internal events)"
  import Constants = RocketSim.Constants;
  import Quat = RocketSim.Math.Quat;
  import GravityJ2 = RocketSim.Environment.GravityJ2;
  import Geodesy = RocketSim.Environment.Geodesy;
  import Atmos = RocketSim.Environment.USStandardAtmosphere1976;
  import Prop = RocketSim.Vehicle.Propulsion;
  import MassProp = RocketSim.Vehicle.MassProperties;
  import Aero = RocketSim.Vehicle.Aero;

  // Initial conditions (defaults = NESC Case 17 in SI)
  parameter Real r_start[3] = {Constants.re, 0.0, 0.0} "Initial ECI position [m]";
  parameter Real v_start[3] = {0.1, Constants.omega_e * Constants.re, 0.0} "Initial ECI velocity [m/s]";
  parameter Real q_start[4] = {1.0, 0.0, 0.0, 0.0} "Initial body-to-ECI quaternion [w, x, y, z]";
  parameter Real omega_start[3] = {0.0, -Constants.omega_e, 0.0} "Initial body angular rate wrt ECI [rad/s]";
  parameter Real m_start = 314000.0 "Initial active vehicle mass [kg]";
  parameter Real k_jet = 0.5 "Exhaust angular-momentum loss fraction (0.5 per NESC Case 17)";
  parameter Real qnorm_gain = 1.0 "Baumgarte quaternion norm stabilization gain [1/s]";
  parameter Real use_smooth_aero = 0.0 "0 = exact NESC tables, 1 = smooth C-inf surrogate";

  // External zero-delay control inputs (scalarized for 9-channel CasADi/JAX ODE AD)
  input Real stage1_cmd = 0.0 "Stage 1 firing flag [0..1]";
  input Real stage2_cmd = 0.0 "Stage 2 firing flag [0..1]";
  input Real staged_cmd = 0.0 "0 = Stage 1 attached, 1 = Stage 1 jettisoned";
  input Real F_ctrl_bx = 0.0 "Ideal external control force X in body frame [N]";
  input Real F_ctrl_by = 0.0 "Ideal external control force Y in body frame [N]";
  input Real F_ctrl_bz = 0.0 "Ideal external control force Z in body frame [N]";
  input Real M_ctrl_bx = 0.0 "Ideal external control moment L in body frame [N*m]";
  input Real M_ctrl_by = 0.0 "Ideal external control moment M in body frame [N*m]";
  input Real M_ctrl_bz = 0.0 "Ideal external control moment N in body frame [N*m]";

  // Minimal 14 continuous states (13 effective + quaternion unit norm)
  Real r_eci[3](start = r_start, each fixed = true) "ECI position [m]";
  Real v_eci[3](start = v_start, each fixed = true) "ECI velocity [m/s]";
  Real q_ib[4](start = q_start, each fixed = true) "Body-to-ECI quaternion [w, x, y, z]";
  Real omega_b[3](start = omega_start, each fixed = true) "Body angular rate wrt ECI [rad/s]";
  Real m(start = m_start, fixed = true) "Active vehicle mass [kg]";

  // Telemetry outputs (SI units)
  output Real r_ecef[3] "ECEF position [m]";
  output Real v_ned[3] "Earth-relative velocity in local NED [m/s]";
  output Real lat_deg "Geodetic latitude [deg]";
  output Real lon_deg "Geodetic longitude [deg]";
  output Real alt_m "Geodetic altitude MSL [m]";
  output Real local_grav_m_s2 "J2 gravitation magnitude [m/s^2]";
  output Real euler_rpy_deg[3] "3-2-1 Euler angles wrt NED {roll, pitch, yaw} [deg]";
  output Real T_K "Ambient temperature [K]";
  output Real P_Pa "Ambient pressure [Pa]";
  output Real rho_kg_m3 "Ambient air density [kg/m^3]";
  output Real a_sound_m_s "Speed of sound [m/s]";
  output Real tas_m_s "True airspeed [m/s]";
  output Real mach "Mach number";
  output Real qbar_Pa "Dynamic pressure [Pa]";
  output Real alpha_deg "Angle of attack [deg]";
  output Real beta_deg "Sideslip angle [deg]";
  output Real F_aero_b[3] "Aerodynamic body force [N]";
  output Real M_aero_cm_b[3] "Aerodynamic body moment about CM [N*m]";
  output Real F_thrust_x "Axial thrust force [N]";
  output Real J_diag[3] "Principal moments of inertia [kg*m^2]";
  output Real dxcg_fwd "CM offset forward of MRC [m]";

protected
  Real lla[3];
  Real C_in[3, 3];
  Real C_ib[3, 3];
  Real C_nb[3, 3];
  Real v_rel_eci[3];
  Real v_rel_b[3];
  Real g_eci[3];
  Real ang[3];
  Real mdot_pos;
  Real Jdot_diag[3];
  Real F_tot_b[3];
  Real F_tot_eci[3];
  Real M_tot_b[3];
  Real gyro[3];
  Real jet_term[3];

equation
  // Geodesy & rotating-atmosphere kinematics
  r_ecef = Geodesy.eciToECEF(r_eci, time);
  lla = Geodesy.ecefToLLA(r_ecef);
  lat_deg = lla[1] * Constants.rad2deg;
  lon_deg = lla[2] * Constants.rad2deg;
  alt_m = lla[3];

  C_in = Geodesy.nedToECIDCM(lla[1], lla[2] + Constants.omega_e * time);
  C_ib = Quat.toDCM(q_ib);
  C_nb = transpose(C_in) * C_ib;
  euler_rpy_deg = Quat.dcmToEuler321Deg(C_nb);

  v_rel_eci = Geodesy.airRelativeVelocityECI(r_eci, v_eci);
  v_ned = transpose(C_in) * v_rel_eci;
  v_rel_b = transpose(C_ib) * v_rel_eci;

  // Environment: J2 gravitation & US76 atmosphere
  g_eci = GravityJ2.accelECI(r_eci);
  local_grav_m_s2 = sqrt(g_eci[1] * g_eci[1] + g_eci[2] * g_eci[2] + g_eci[3] * g_eci[3]);
  T_K = Atmos.temperature(alt_m);
  P_Pa = Atmos.pressure(alt_m);
  rho_kg_m3 = Atmos.density(alt_m);
  a_sound_m_s = Atmos.speedOfSound(alt_m);

  // Air data
  tas_m_s = sqrt(v_rel_b[1] * v_rel_b[1] + v_rel_b[2] * v_rel_b[2] + v_rel_b[3] * v_rel_b[3]);
  mach = Atmos.machNumber(tas_m_s, alt_m);
  qbar_Pa = 0.5 * rho_kg_m3 * tas_m_s * tas_m_s;
  ang = Aero.aeroAnglesDeg(v_rel_b);
  alpha_deg = ang[1];
  beta_deg = ang[2];

  // Propulsion & variable mass properties
  F_thrust_x = Prop.thrustX(stage1_cmd, stage2_cmd);
  mdot_pos = Prop.massFlowRate(stage1_cmd, stage2_cmd);
  J_diag = MassProp.inertiaDiag(m, staged_cmd);
  Jdot_diag = MassProp.inertiaRateDiag(m, staged_cmd, mdot_pos);
  dxcg_fwd = MassProp.cmWrtMrcX(m, staged_cmd);

  // Aerodynamics transferred from MRC to CM
  F_aero_b = Aero.aeroForceBody(v_rel_b, qbar_Pa, use_smooth_aero);
  M_aero_cm_b = Aero.aeroMomentCmBody(v_rel_b, qbar_Pa, F_aero_b, dxcg_fwd, use_smooth_aero);

  // Total wrench in body frame
  F_tot_b = {F_thrust_x + F_aero_b[1] + F_ctrl_bx, F_aero_b[2] + F_ctrl_by, F_aero_b[3] + F_ctrl_bz};
  F_tot_eci = C_ib * F_tot_b;
  M_tot_b = {M_aero_cm_b[1] + M_ctrl_bx, M_aero_cm_b[2] + M_ctrl_by, M_aero_cm_b[3] + M_ctrl_bz};

  // Rotational coupling & jet damping: J*omega_dot = M - omega x (J*omega) - (1 - k_jet)*Jdot*omega
  gyro = {
    omega_b[2] * (J_diag[3] * omega_b[3]) - omega_b[3] * (J_diag[2] * omega_b[2]),
    omega_b[3] * (J_diag[1] * omega_b[1]) - omega_b[1] * (J_diag[3] * omega_b[3]),
    omega_b[1] * (J_diag[2] * omega_b[2]) - omega_b[2] * (J_diag[1] * omega_b[1])
  };
  jet_term = {
    (1.0 - k_jet) * Jdot_diag[1] * omega_b[1],
    (1.0 - k_jet) * Jdot_diag[2] * omega_b[2],
    (1.0 - k_jet) * Jdot_diag[3] * omega_b[3]
  };

  // Explicit 14-state ODEs
  der(r_eci) = v_eci;
  der(v_eci) = F_tot_eci / m + g_eci;
  der(q_ib) = Quat.kinematics(q_ib, omega_b, qnorm_gain);
  der(omega_b) = {
    (M_tot_b[1] - gyro[1] - jet_term[1]) / J_diag[1],
    (M_tot_b[2] - gyro[2] - jet_term[2]) / J_diag[2],
    (M_tot_b[3] - gyro[3] - jet_term[3]) / J_diag[3]
  };
  der(m) = -mdot_pos;
end RocketPlant6DOF;
