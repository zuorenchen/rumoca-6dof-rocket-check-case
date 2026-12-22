within RocketSim.Plant;
model PassiveBrick6DOF "Minimal 13-state passive asymmetric brick 6-DoF plant (NESC Case 2)"
  import Constants = RocketSim.Constants;
  import Quat = RocketSim.Math.Quat;
  import GravityJ2 = RocketSim.Environment.GravityJ2;
  import Geodesy = RocketSim.Environment.Geodesy;
  import Atmos = RocketSim.Environment.USStandardAtmosphere1976;

  // Defaults = NESC brick_inertia.dml converted to SI
  parameter Real mass_kg = 0.155404754 * Constants.slug2kg;
  parameter Real Ixx = 0.00189422 * Constants.slug2kg * Constants.ft2m * Constants.ft2m;
  parameter Real Iyy = 0.006211019 * Constants.slug2kg * Constants.ft2m * Constants.ft2m;
  parameter Real Izz = 0.007194665 * Constants.slug2kg * Constants.ft2m * Constants.ft2m;
  parameter Real S_ref_m2 = 0.22222 * Constants.ft2m * Constants.ft2m;
  parameter Real CD = 0.0;
  parameter Real r_start[3] = {Constants.re, 0.0, 0.0};
  parameter Real v_start[3] = {0.0, Constants.omega_e * Constants.re, 0.0};
  parameter Real q_start[4] = {1.0, 0.0, 0.0, 0.0};
  parameter Real omega_start[3] = {0.0, 0.0, 0.0};
  parameter Real qnorm_gain = 1.0;

  // Minimal 13 continuous states
  Real r_eci[3](start = r_start, each fixed = true);
  Real v_eci[3](start = v_start, each fixed = true);
  Real q_ib[4](start = q_start, each fixed = true);
  Real omega_b[3](start = omega_start, each fixed = true);

  // Telemetry outputs (SI units)
  output Real r_ecef[3];
  output Real v_ned[3];
  output Real lat_deg;
  output Real lon_deg;
  output Real alt_m;
  output Real local_grav_m_s2;
  output Real euler_rpy_deg[3];
  output Real T_K;
  output Real P_Pa;
  output Real rho_kg_m3;
  output Real a_sound_m_s;
  output Real tas_m_s;
  output Real mach;
  output Real qbar_Pa;
  output Real F_aero_b[3];

protected
  Real lla[3];
  Real C_in[3, 3];
  Real C_ib[3, 3];
  Real C_nb[3, 3];
  Real v_rel_eci[3];
  Real v_rel_b[3];
  Real g_eci[3];
  Real F_aero_eci[3];
  Real gyro[3];

equation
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

  g_eci = GravityJ2.accelECI(r_eci);
  local_grav_m_s2 = sqrt(g_eci[1] * g_eci[1] + g_eci[2] * g_eci[2] + g_eci[3] * g_eci[3]);
  T_K = Atmos.temperature(alt_m);
  P_Pa = Atmos.pressure(alt_m);
  rho_kg_m3 = Atmos.density(alt_m);
  a_sound_m_s = Atmos.speedOfSound(alt_m);

  tas_m_s = sqrt(v_rel_b[1] * v_rel_b[1] + v_rel_b[2] * v_rel_b[2] + v_rel_b[3] * v_rel_b[3]);
  mach = Atmos.machNumber(tas_m_s, alt_m);
  qbar_Pa = 0.5 * rho_kg_m3 * tas_m_s * tas_m_s;
  F_aero_b = (-0.5 * rho_kg_m3 * S_ref_m2 * CD * tas_m_s) * v_rel_b;
  F_aero_eci = C_ib * F_aero_b;

  gyro = {
    omega_b[2] * (Izz * omega_b[3]) - omega_b[3] * (Iyy * omega_b[2]),
    omega_b[3] * (Ixx * omega_b[1]) - omega_b[1] * (Izz * omega_b[3]),
    omega_b[1] * (Iyy * omega_b[2]) - omega_b[2] * (Ixx * omega_b[1])
  };

  der(r_eci) = v_eci;
  der(v_eci) = F_aero_eci / mass_kg + g_eci;
  der(q_ib) = Quat.kinematics(q_ib, omega_b, qnorm_gain);
  der(omega_b) = {-gyro[1] / Ixx, -gyro[2] / Iyy, -gyro[3] / Izz};
end PassiveBrick6DOF;
