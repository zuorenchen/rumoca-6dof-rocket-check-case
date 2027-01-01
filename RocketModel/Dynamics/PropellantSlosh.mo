within RocketModel.Dynamics;
model PropellantSlosh "Toggleable 2-tank (LOX + RP-1) Dodge cylindrical propellant sloshing (8 states, zero algebraic loops)"
  import Constants = RocketModel.Constants;

  // NOTE: Blend with `enabled` arithmetically so Rumoca 0.11.1 keeps runtime p[] slots.
  parameter Real enabled = 1.0 "1 = sloshing coupling enabled, 0 = frozen zero slosh";
  parameter Real xi1 = 1.84118 "First root of J1'(xi) = 0 for cylindrical tank";
  parameter Real tank_radius_m = 0.58 "Inner cylindrical tank radius [m]";
  parameter Real a_x_min_mps2 = 0.05 "Smooth floor for axial accel during coast [m/s^2]";
  parameter Real of_ratio = 2.27 "LOX / RP-1 mixture ratio by mass";
  parameter Real rho_lox = 1141.0 "LOX density [kg/m^3]";
  parameter Real rho_rp1 = 810.0 "RP-1 density [kg/m^3]";

  parameter Real s1_m_full = 13160.0;
  parameter Real s1_m_empty = 3710.0;
  parameter Real s2_m_full = 2710.0;
  parameter Real s2_m_empty = 460.0;

  parameter Real s1_lox_x_bot = 12.74 "S1 LOX tank bottom station (VRS +X aft) [m]";
  parameter Real s1_rp1_x_bot = 16.38 "S1 RP-1 tank bottom station (VRS +X aft) [m]";
  parameter Real s2_lox_x_bot = 4.30 "S2 LOX tank bottom station (VRS +X aft) [m]";
  parameter Real s2_rp1_x_bot = 5.26 "S2 RP-1 tank bottom station (VRS +X aft) [m]";

  parameter Real s1_lox_zeta = 0.03;
  parameter Real s1_rp1_zeta = 0.03;
  parameter Real s2_lox_zeta = 0.03;
  parameter Real s2_rp1_zeta = 0.03;

  // Driven by parent plant (no `input` for Rumoca flattening)
  Real mass_kg "Instantaneous total active vehicle mass [kg]";
  Real staged_cmd "0 = Stage 1 active, 1 = Stage 2 active";
  Real x_cm_vrs_m "Instantaneous vehicle CM station (VRS +X aft) [m]";
  Real a_x_mps2 "Body +X non-gravitational axial acceleration [m/s^2]";
  Real F_ext_lat_b[2] "External non-slosh lateral forces {Fy, Fz} in body frame [N]";
  Real I_yy_tot "Total vehicle transverse moment of inertia Iyy = Izz [kg*m^2]";
  Real rhs_omega_lat[2] "Moment minus gyro/jet term {rhs_wy, rhs_wz} [N*m]";
  Real ddot_flex_lox[2] "Flex acceleration at LOX tank {y, z} [m/s^2]";
  Real ddot_flex_rp1[2] "Flex acceleration at RP-1 tank {y, z} [m/s^2]";

  // 8 continuous states: [qy1, qdy1, qz1, qdz1, qy2, qdy2, qz2, qdz2] (tank 1 = LOX, tank 2 = RP-1)
  Real qy1(start = 0.0, fixed = true);
  Real qdy1(start = 0.0, fixed = true);
  Real qz1(start = 0.0, fixed = true);
  Real qdz1(start = 0.0, fixed = true);
  Real qy2(start = 0.0, fixed = true);
  Real qdy2(start = 0.0, fixed = true);
  Real qz2(start = 0.0, fixed = true);
  Real qdz2(start = 0.0, fixed = true);

  // Outputs
  Real m_s1 "Active LOX slosh mass [kg]";
  Real m_s2 "Active RP-1 slosh mass [kg]";
  Real m_0 "Reduced hull lateral mass m - m_s1 - m_s2 [kg]";
  Real I_0_yy "Reduced hull transverse inertia Iyy - sum(m_s * x_p^2) [kg*m^2]";
  Real omega_s1 "LOX 1st slosh natural frequency [rad/s]";
  Real omega_s2 "RP-1 1st slosh natural frequency [rad/s]";
  Real x_p1 "LOX slosh mass station forward of CM (+x_b) [m]";
  Real x_p2 "RP-1 slosh mass station forward of CM (+x_b) [m]";
  Real F_s1_b[2] "LOX slosh reaction force on hull {Fy, Fz} [N]";
  Real F_s2_b[2] "RP-1 slosh reaction force on hull {Fy, Fz} [N]";
  Real F_s_tot_b[2] "Total slosh reaction force on hull {Fy, Fz} [N]";
  Real M_s_tot_b[2] "Total slosh reaction moment about CM {My, Mz} [N*m]";

protected
  Real area_t;
  Real m_prop1_tot; Real m_prop2_tot;
  Real m_rem;
  Real of_f1; Real of_f2;
  Real m_lox; Real m_rp1;
  Real h1; Real h2;
  Real th1; Real th2;
  Real k_mass;
  Real a_x_eff;
  Real w1_sq; Real w2_sq;
  Real z1; Real z2;
  Real x_bot1; Real x_bot2;
  Real x_p1_vrs; Real x_p2_vrs;
  Real a_hull_y; Real a_hull_z;
  Real wdot_y; Real wdot_z;

equation
  area_t = Constants.pi * tank_radius_m * tank_radius_m;
  of_f1 = of_ratio / (1.0 + of_ratio);
  of_f2 = 1.0 / (1.0 + of_ratio);

  m_prop1_tot = max(mass_kg - s1_m_empty, 0.0);
  m_prop2_tot = max(mass_kg - s2_m_empty, 0.0);
  m_rem = if noEvent(staged_cmd > 0.5) then min(m_prop2_tot, s2_m_full - s2_m_empty)
          else min(m_prop1_tot, s1_m_full - s1_m_empty);
  m_lox = m_rem * of_f1;
  m_rp1 = m_rem * of_f2;

  h1 = m_lox / (rho_lox * area_t);
  h2 = m_rp1 / (rho_rp1 * area_t);
  th1 = tanh(xi1 * h1 / tank_radius_m);
  th2 = tanh(xi1 * h2 / tank_radius_m);

  k_mass = 2.0 / (xi1 * (xi1 * xi1 - 1.0));
  m_s1 = enabled * (rho_lox * Constants.pi * tank_radius_m * tank_radius_m * tank_radius_m * k_mass * th1);
  m_s2 = enabled * (rho_rp1 * Constants.pi * tank_radius_m * tank_radius_m * tank_radius_m * k_mass * th2);

  // Smooth axial acceleration floor for coast / low-thrust
  a_x_eff = max(a_x_mps2, a_x_min_mps2);
  w1_sq = (a_x_eff * xi1 / tank_radius_m) * th1;
  w2_sq = (a_x_eff * xi1 / tank_radius_m) * th2;
  omega_s1 = sqrt(max(w1_sq, 0.0) + 1.0e-12);
  omega_s2 = sqrt(max(w2_sq, 0.0) + 1.0e-12);

  z1 = if noEvent(staged_cmd > 0.5) then s2_lox_zeta else s1_lox_zeta;
  z2 = if noEvent(staged_cmd > 0.5) then s2_rp1_zeta else s1_rp1_zeta;
  x_bot1 = if noEvent(staged_cmd > 0.5) then s2_lox_x_bot else s1_lox_x_bot;
  x_bot2 = if noEvent(staged_cmd > 0.5) then s2_rp1_x_bot else s1_rp1_x_bot;

  x_p1_vrs = (x_bot1 - h1) + (tank_radius_m / xi1) * tanh(0.5 * xi1 * h1 / tank_radius_m);
  x_p2_vrs = (x_bot2 - h2) + (tank_radius_m / xi1) * tanh(0.5 * xi1 * h2 / tank_radius_m);
  x_p1 = x_cm_vrs_m - x_p1_vrs;
  x_p2 = x_cm_vrs_m - x_p2_vrs;

  // Reaction forces & moments on hull depend only on slosh states (zero algebraic loop)
  F_s1_b[1] = m_s1 * (w1_sq * qy1 + 2.0 * z1 * omega_s1 * qdy1);
  F_s1_b[2] = m_s1 * (w1_sq * qz1 + 2.0 * z1 * omega_s1 * qdz1);
  F_s2_b[1] = m_s2 * (w2_sq * qy2 + 2.0 * z2 * omega_s2 * qdy2);
  F_s2_b[2] = m_s2 * (w2_sq * qz2 + 2.0 * z2 * omega_s2 * qdz2);

  F_s_tot_b[1] = enabled * (F_s1_b[1] + F_s2_b[1]);
  F_s_tot_b[2] = enabled * (F_s1_b[2] + F_s2_b[2]);
  M_s_tot_b[1] = enabled * (
    -x_p1 * F_s1_b[2] - m_s1 * a_x_mps2 * qz1
    -x_p2 * F_s2_b[2] - m_s2 * a_x_mps2 * qz2
  );
  M_s_tot_b[2] = enabled * (
    x_p1 * F_s1_b[1] + m_s1 * a_x_mps2 * qy1
    + x_p2 * F_s2_b[1] + m_s2 * a_x_mps2 * qy2
  );

  // Reduced hull lateral mass & transverse inertia (clamped safely positive)
  m_0 = max(mass_kg - m_s1 - m_s2, 0.2 * mass_kg);
  I_0_yy = max(I_yy_tot - m_s1 * x_p1 * x_p1 - m_s2 * x_p2 * x_p2, 0.2 * I_yy_tot);

  // Explicit hull accelerations (strictly matches CoreRigidBody6DOF with m_0 and I_0_yy)
  a_hull_y = (F_ext_lat_b[1] + F_s_tot_b[1]) / m_0;
  a_hull_z = (F_ext_lat_b[2] + F_s_tot_b[2]) / m_0;
  wdot_y = (rhs_omega_lat[1] + M_s_tot_b[1]) / I_0_yy;
  wdot_z = (rhs_omega_lat[2] + M_s_tot_b[2]) / I_0_yy;

  // Explicit slosh ODEs (cleanly zeroed when disabled)
  der(qy1) = enabled * qdy1;
  der(qz1) = enabled * qdz1;
  der(qy2) = enabled * qdy2;
  der(qz2) = enabled * qdz2;

  der(qdy1) = enabled * (
    -a_hull_y - x_p1 * wdot_z - w1_sq * qy1 - 2.0 * z1 * omega_s1 * qdy1 - ddot_flex_lox[1]
  );
  der(qdz1) = enabled * (
    -a_hull_z + x_p1 * wdot_y - w1_sq * qz1 - 2.0 * z1 * omega_s1 * qdz1 - ddot_flex_lox[2]
  );
  der(qdy2) = enabled * (
    -a_hull_y - x_p2 * wdot_z - w2_sq * qy2 - 2.0 * z2 * omega_s2 * qdy2 - ddot_flex_rp1[1]
  );
  der(qdz2) = enabled * (
    -a_hull_z + x_p2 * wdot_y - w2_sq * qz2 - 2.0 * z2 * omega_s2 * qdz2 - ddot_flex_rp1[2]
  );
end PropellantSlosh;
