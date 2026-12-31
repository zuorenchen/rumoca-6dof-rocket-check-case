within RocketModel.Dynamics;
model FlexBody "Toggleable 2-mode x 2-plane mass-orthogonal flexible bending model (8 states, zero algebraic loops)"
  import Constants = RocketModel.Constants;

  // NOTE: Blend with `enabled` arithmetically so Rumoca 0.11.1 keeps runtime p[] slots.
  parameter Real enabled = 1.0 "1 = flexible bending modes enabled, 0 = rigid body";
  parameter Real gen_mass_frac = 0.25 "Generalized mass fraction M_f = gen_mass_frac * m (0.25 for phi(nose)=1)";

  parameter Real s1_m_full = 13160.0;
  parameter Real s1_m_empty = 3710.0;
  parameter Real s2_m_full = 2710.0;
  parameter Real s2_m_empty = 460.0;

  parameter Real s1_f1_full_hz = 5.40;
  parameter Real s1_f1_empty_hz = 10.17;
  parameter Real s1_zeta1 = 0.008;
  parameter Real s1_f2_full_hz = 14.88;
  parameter Real s1_f2_empty_hz = 28.03;
  parameter Real s1_zeta2 = 0.010;
  parameter Real s1_phi1_imu = 0.3120;
  parameter Real s1_phi1_cp = -0.0992;
  parameter Real s1_phi1_lox = -0.5805;
  parameter Real s1_phi1_rp1 = 0.1676;
  parameter Real s1_phi1_noz = 0.8709;
  parameter Real s1_sig1_imu = -0.2453;
  parameter Real s1_sig1_noz = 0.2581;
  parameter Real s1_phi2_imu = -0.1175;
  parameter Real s1_phi2_cp = -0.5847;
  parameter Real s1_phi2_lox = 0.2900;
  parameter Real s1_phi2_rp1 = 0.3130;
  parameter Real s1_phi2_noz = -0.7818;
  parameter Real s1_sig2_imu = -0.3526;
  parameter Real s1_sig2_noz = -0.4359;

  parameter Real s2_f1_full_hz = 18.0;
  parameter Real s2_f1_empty_hz = 25.0;
  parameter Real s2_zeta1 = 0.015;
  parameter Real s2_f2_full_hz = 35.0;
  parameter Real s2_f2_empty_hz = 40.0;
  parameter Real s2_zeta2 = 0.020;
  parameter Real s2_phi1_imu = 0.20;
  parameter Real s2_phi1_cp = 0.0;
  parameter Real s2_phi1_lox = -0.15;
  parameter Real s2_phi1_rp1 = 0.10;
  parameter Real s2_phi1_noz = 0.35;
  parameter Real s2_sig1_imu = -0.12;
  parameter Real s2_sig1_noz = 0.15;
  parameter Real s2_phi2_imu = -0.08;
  parameter Real s2_phi2_cp = 0.0;
  parameter Real s2_phi2_lox = 0.10;
  parameter Real s2_phi2_rp1 = 0.08;
  parameter Real s2_phi2_noz = -0.25;
  parameter Real s2_sig2_imu = -0.15;
  parameter Real s2_sig2_noz = -0.20;

  // Driven by parent plant (no `input` for Rumoca flattening)
  Real mass_kg "Instantaneous vehicle mass [kg]";
  Real staged_cmd "0 = Stage 1, 1 = Stage 2";
  Real thrust_n "Instantaneous axial thrust [N]";
  Real a_x_mps2 "Body +X non-gravitational axial acceleration [m/s^2]";
  Real F_tvc_lat[2] "Lateral TVC forces {Fy, Fz} [N]";
  Real F_aero_lat[2] "Lateral aero forces {Fy, Fz} [N]";
  Real F_slosh_lox[2] "LOX slosh reaction force on hull {Fy, Fz} [N]";
  Real F_slosh_rp1[2] "RP-1 slosh reaction force on hull {Fy, Fz} [N]";

  // 8 continuous modal states: eta_{y/z, 1/2} and rates (normalized to phi(nose) = 1.0)
  Real eta_y1(start = 0.0, fixed = true);
  Real etad_y1(start = 0.0, fixed = true);
  Real eta_z1(start = 0.0, fixed = true);
  Real etad_z1(start = 0.0, fixed = true);
  Real eta_y2(start = 0.0, fixed = true);
  Real etad_y2(start = 0.0, fixed = true);
  Real eta_z2(start = 0.0, fixed = true);
  Real etad_z2(start = 0.0, fixed = true);

  // Outputs
  Real f1_hz "Current Mode 1 bending frequency [Hz]";
  Real f2_hz "Current Mode 2 bending frequency [Hz]";
  Real theta_noz_flex[2] "Structural gimbal angle perturbation {delta_y_flex, delta_z_flex} [rad]";
  Real M_flex_tvc_b[2] "Thrust lateral offset moment about CM {My, Mz} [N*m]";
  Real domega_imu_b[3] "Local bending angular rate added to IMU {wx, wy, wz} [rad/s]";
  Real df_imu_b[3] "Local bending specific force added to IMU {fx, fy, fz} [m/s^2]";
  Real ddot_flex_lox[2] "Lateral bending accel at LOX tank {y, z} [m/s^2]";
  Real ddot_flex_rp1[2] "Lateral bending accel at RP-1 tank {y, z} [m/s^2]";
  Real w_nose[2] "Total nose-tip bending deflection {y, z} [m]";

protected
  Real m_frac1; Real m_frac2;
  Real f1_s1; Real f1_s2;
  Real f2_s1; Real f2_s2;
  Real w1; Real w2;
  Real z1; Real z2;
  Real m_gen;
  Real p1_imu; Real p1_cp; Real p1_lox; Real p1_rp1; Real p1_noz;
  Real sg1_imu; Real sg1_noz;
  Real p2_imu; Real p2_cp; Real p2_lox; Real p2_rp1; Real p2_noz;
  Real sg2_imu; Real sg2_noz;
  Real Q_y1; Real Q_z1; Real Q_y2; Real Q_z2;
  Real dd_y1; Real dd_z1; Real dd_y2; Real dd_z2;

equation
  // Mass-scheduled frequencies (linear in propellant fraction -> matches full & empty endpoints exactly)
  m_frac1 = min(max((s1_m_full - mass_kg) / (s1_m_full - s1_m_empty), 0.0), 1.0);
  m_frac2 = min(max((s2_m_full - mass_kg) / (s2_m_full - s2_m_empty), 0.0), 1.0);
  f1_s1 = s1_f1_full_hz + (s1_f1_empty_hz - s1_f1_full_hz) * m_frac1;
  f1_s2 = s2_f1_full_hz + (s2_f1_empty_hz - s2_f1_full_hz) * m_frac2;
  f2_s1 = s1_f2_full_hz + (s1_f2_empty_hz - s1_f2_full_hz) * m_frac1;
  f2_s2 = s2_f2_full_hz + (s2_f2_empty_hz - s2_f2_full_hz) * m_frac2;

  f1_hz = if noEvent(staged_cmd > 0.5) then f1_s2 else f1_s1;
  f2_hz = if noEvent(staged_cmd > 0.5) then f2_s2 else f2_s1;
  w1 = 2.0 * Constants.pi * f1_hz;
  w2 = 2.0 * Constants.pi * f2_hz;
  z1 = if noEvent(staged_cmd > 0.5) then s2_zeta1 else s1_zeta1;
  z2 = if noEvent(staged_cmd > 0.5) then s2_zeta2 else s1_zeta2;

  p1_imu = if noEvent(staged_cmd > 0.5) then s2_phi1_imu else s1_phi1_imu;
  p1_cp  = if noEvent(staged_cmd > 0.5) then s2_phi1_cp  else s1_phi1_cp;
  p1_lox = if noEvent(staged_cmd > 0.5) then s2_phi1_lox else s1_phi1_lox;
  p1_rp1 = if noEvent(staged_cmd > 0.5) then s2_phi1_rp1 else s1_phi1_rp1;
  p1_noz = if noEvent(staged_cmd > 0.5) then s2_phi1_noz else s1_phi1_noz;
  sg1_imu = if noEvent(staged_cmd > 0.5) then s2_sig1_imu else s1_sig1_imu;
  sg1_noz = if noEvent(staged_cmd > 0.5) then s2_sig1_noz else s1_sig1_noz;

  p2_imu = if noEvent(staged_cmd > 0.5) then s2_phi2_imu else s1_phi2_imu;
  p2_cp  = if noEvent(staged_cmd > 0.5) then s2_phi2_cp  else s1_phi2_cp;
  p2_lox = if noEvent(staged_cmd > 0.5) then s2_phi2_lox else s1_phi2_lox;
  p2_rp1 = if noEvent(staged_cmd > 0.5) then s2_phi2_rp1 else s1_phi2_rp1;
  p2_noz = if noEvent(staged_cmd > 0.5) then s2_phi2_noz else s1_phi2_noz;
  sg2_imu = if noEvent(staged_cmd > 0.5) then s2_sig2_imu else s1_sig2_imu;
  sg2_noz = if noEvent(staged_cmd > 0.5) then s2_sig2_noz else s1_sig2_noz;

  m_gen = max(gen_mass_frac * mass_kg, 10.0);

  // Generalized forces (nozzle TVC, aero CP, LOX + RP-1 slosh)
  Q_y1 = p1_noz * F_tvc_lat[1] + p1_cp * F_aero_lat[1] + p1_lox * F_slosh_lox[1] + p1_rp1 * F_slosh_rp1[1];
  Q_z1 = p1_noz * F_tvc_lat[2] + p1_cp * F_aero_lat[2] + p1_lox * F_slosh_lox[2] + p1_rp1 * F_slosh_rp1[2];
  Q_y2 = p2_noz * F_tvc_lat[1] + p2_cp * F_aero_lat[1] + p2_lox * F_slosh_lox[1] + p2_rp1 * F_slosh_rp1[1];
  Q_z2 = p2_noz * F_tvc_lat[2] + p2_cp * F_aero_lat[2] + p2_lox * F_slosh_lox[2] + p2_rp1 * F_slosh_rp1[2];

  // Modal accelerations
  dd_y1 = enabled * (Q_y1 / m_gen - 2.0 * z1 * w1 * etad_y1 - w1 * w1 * eta_y1);
  dd_z1 = enabled * (Q_z1 / m_gen - 2.0 * z1 * w1 * etad_z1 - w1 * w1 * eta_z1);
  dd_y2 = enabled * (Q_y2 / m_gen - 2.0 * z2 * w2 * etad_y2 - w2 * w2 * eta_y2);
  dd_z2 = enabled * (Q_z2 / m_gen - 2.0 * z2 * w2 * etad_z2 - w2 * w2 * eta_z2);

  der(eta_y1) = enabled * etad_y1;
  der(eta_z1) = enabled * etad_z1;
  der(eta_y2) = enabled * etad_y2;
  der(eta_z2) = enabled * etad_z2;
  der(etad_y1) = dd_y1;
  der(etad_z1) = dd_z1;
  der(etad_y2) = dd_y2;
  der(etad_z2) = dd_z2;

  // TVC nozzle structural slope & lateral thrust offset moment
  theta_noz_flex[1] = enabled * (-(sg1_noz * eta_z1 + sg2_noz * eta_z2));
  theta_noz_flex[2] = enabled * (sg1_noz * eta_y1 + sg2_noz * eta_y2);
  M_flex_tvc_b[1] = enabled * (thrust_n * (p1_noz * eta_z1 + p2_noz * eta_z2));
  M_flex_tvc_b[2] = enabled * (-thrust_n * (p1_noz * eta_y1 + p2_noz * eta_y2));

  // Local IMU angular-rate & specific-force coupling (exact small-angle sensor frame projection)
  domega_imu_b[1] = 0.0;
  domega_imu_b[2] = enabled * (sg1_imu * etad_z1 + sg2_imu * etad_z2);
  domega_imu_b[3] = enabled * (-(sg1_imu * etad_y1 + sg2_imu * etad_y2));

  df_imu_b[1] = 0.0;
  df_imu_b[2] = enabled * ((p1_imu * dd_y1 + p2_imu * dd_y2) + a_x_mps2 * (sg1_imu * eta_y1 + sg2_imu * eta_y2));
  df_imu_b[3] = enabled * ((p1_imu * dd_z1 + p2_imu * dd_z2) + a_x_mps2 * (sg1_imu * eta_z1 + sg2_imu * eta_z2));

  // Bending accelerations transferred to active propellant tanks
  ddot_flex_lox[1] = enabled * (p1_lox * dd_y1 + p2_lox * dd_y2);
  ddot_flex_lox[2] = enabled * (p1_lox * dd_z1 + p2_lox * dd_z2);
  ddot_flex_rp1[1] = enabled * (p1_rp1 * dd_y1 + p2_rp1 * dd_y2);
  ddot_flex_rp1[2] = enabled * (p1_rp1 * dd_z1 + p2_rp1 * dd_z2);

  // Nose-tip deflection (phi(nose) = 1.0)
  w_nose[1] = enabled * (eta_y1 + eta_y2);
  w_nose[2] = enabled * (eta_z1 + eta_z2);
end FlexBody;
