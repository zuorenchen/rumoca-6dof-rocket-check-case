within RocketSim.Plant;
partial model RigidBodyBase6DOF "Shared 13-state rigid-body 6-DoF EOM, WGS-84 geodesy, J2 gravity, and US76 environment"
  import Constants = RocketSim.Constants;
  import Quat = RocketSim.Math.Quat;
  import GravityJ2 = RocketSim.Environment.GravityJ2;
  import Geodesy = RocketSim.Environment.Geodesy;
  import Atmos = RocketSim.Environment.USStandardAtmosphere1976;

  // Shared initial-condition and quaternion-stabilization parameters
  parameter Real r_start[3] = {Constants.re, 0.0, 0.0} "Initial ECI position [m]";
  parameter Real v_start[3] = {0.0, Constants.omega_e * Constants.re, 0.0} "Initial ECI velocity [m/s]";
  parameter Real q_start[4] = {1.0, 0.0, 0.0, 0.0} "Initial body-to-ECI quaternion [w, x, y, z]";
  parameter Real omega_start[3] = {0.0, 0.0, 0.0} "Initial body angular rate wrt ECI [rad/s]";
  parameter Real wind_n0_mps = 0.0 "Northward wind at MSL [m/s] (wind = direction air moves toward)";
  parameter Real wind_e0_mps = 0.0 "Eastward wind at MSL [m/s]";
  parameter Real wind_n_slope = 0.0 "Northward wind gradient with altitude [1/s]";
  parameter Real wind_e_slope = 0.0 "Eastward wind gradient with altitude [1/s]";
  parameter Real earth_omega = Constants.omega_e "Earth sidereal rotation rate [rad/s] (0 for non-rotating)";
  parameter Real use_spherical_earth = 0.0 "0 = WGS-84 ellipsoid, 1 = spherical Earth (r_sphere)";
  parameter Real gravity_j2_scale = 1.0 "1 = J2 gravity, 0 = inverse-square 1/r^2";
  parameter Real qnorm_gain = 1.0 "Baumgarte quaternion norm stabilization gain [1/s]";

  // Minimal 13 shared continuous states (slots 0..12)
  Real r_eci[3](start = r_start, each fixed = true) "ECI position [m]";
  Real v_eci[3](start = v_start, each fixed = true) "ECI velocity [m/s]";
  Real q_ib[4](start = q_start, each fixed = true) "Body-to-ECI quaternion [w, x, y, z]";
  Real omega_b[3](start = omega_start, each fixed = true) "Body angular rate wrt ECI [rad/s]";

  // Shared telemetry outputs (SI units)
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
  output Real F_aero_b[3] "Aerodynamic body force [N]";

protected
  // Shared kinematics & environment intermediates
  Real lla[3];
  Real C_in[3, 3];
  Real C_ib[3, 3];
  Real C_nb[3, 3];
  Real v_rel_eci[3];
  Real wind_ned[3];
  Real wind_eci[3];
  Real v_rel_b[3];
  Real g_eci[3];
  Real F_tot_eci[3];
  Real gyro[3];

  // Extension hooks provided by concrete subclasses
  Real mass_inst "Instantaneous vehicle mass [kg]";
  Real J_body[3] "Principal moments of inertia {Ixx, Iyy, Izz} [kg*m^2]";
  Real F_tot_b[3] "Total non-gravity force in body frame [N]";
  Real M_net_b[3] "Net body moment excluding gyroscopic term (may include jet damping) [N*m]";

equation
  // Geodesy & rotating-atmosphere kinematics
  r_ecef = Geodesy.eciToECEFRate(r_eci, time, earth_omega);
  lla = Geodesy.ecefToLLASelect(r_ecef, use_spherical_earth);
  lat_deg = lla[1] * Constants.rad2deg;
  lon_deg = lla[2] * Constants.rad2deg;
  alt_m = lla[3];

  C_in = Geodesy.nedToECIDCM(lla[1], lla[2] + earth_omega * time);
  C_ib = Quat.toDCM(q_ib);
  C_nb = transpose(C_in) * C_ib;
  euler_rpy_deg = Quat.dcmToEuler321Deg(C_nb);

  wind_ned = {wind_n0_mps + wind_n_slope * alt_m, wind_e0_mps + wind_e_slope * alt_m, 0.0};
  wind_eci = C_in * wind_ned;
  v_ned = transpose(C_in) * Geodesy.airRelativeVelocityECIRate(r_eci, v_eci, earth_omega);
  v_rel_eci = Geodesy.airRelativeVelocityECIRate(r_eci, v_eci, earth_omega) - wind_eci;
  v_rel_b = transpose(C_ib) * v_rel_eci;

  // Environment: J2 / inverse-square gravitation & US76 atmosphere
  g_eci = GravityJ2.accelECIModal(r_eci, Constants.mu, gravity_j2_scale);
  local_grav_m_s2 = sqrt(g_eci[1] * g_eci[1] + g_eci[2] * g_eci[2] + g_eci[3] * g_eci[3]);
  T_K = Atmos.temperature(alt_m);
  P_Pa = Atmos.pressure(alt_m);
  rho_kg_m3 = Atmos.density(alt_m);
  a_sound_m_s = Atmos.speedOfSound(alt_m);

  // Air data
  tas_m_s = sqrt(v_rel_b[1] * v_rel_b[1] + v_rel_b[2] * v_rel_b[2] + v_rel_b[3] * v_rel_b[3]);
  mach = Atmos.machNumber(tas_m_s, alt_m);
  qbar_Pa = 0.5 * rho_kg_m3 * tas_m_s * tas_m_s;

  // Core 6-DoF rigid-body EOMs
  F_tot_eci = C_ib * F_tot_b;
  gyro = {
    omega_b[2] * (J_body[3] * omega_b[3]) - omega_b[3] * (J_body[2] * omega_b[2]),
    omega_b[3] * (J_body[1] * omega_b[1]) - omega_b[1] * (J_body[3] * omega_b[3]),
    omega_b[1] * (J_body[2] * omega_b[2]) - omega_b[2] * (J_body[1] * omega_b[1])
  };

  der(r_eci) = v_eci;
  der(v_eci) = F_tot_eci / mass_inst + g_eci;
  der(q_ib) = Quat.kinematics(q_ib, omega_b, qnorm_gain);
  der(omega_b) = {
    (M_net_b[1] - gyro[1]) / J_body[1],
    (M_net_b[2] - gyro[2]) / J_body[2],
    (M_net_b[3] - gyro[3]) / J_body[3]
  };
end RigidBodyBase6DOF;
