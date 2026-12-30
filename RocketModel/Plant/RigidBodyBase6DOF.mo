within RocketModel.Plant;
partial model RigidBodyBase6DOF "Shared atmospheric 13-state 6-DoF base (WGS-84/spherical, J2/1/r^2, US76, wind)"
  extends CoreRigidBody6DOF;
  import Constants = RocketModel.Constants;
  import Quat = RocketModel.Math.Quat;
  import GravityJ2 = RocketModel.Environment.GravityJ2;
  import Geodesy = RocketModel.Environment.Geodesy;
  import Atmos = RocketModel.Environment.USStandardAtmosphere1976;

  // Atmospheric environment parameters (kept before RocketPlant6DOF's use_smooth_aero)
  parameter Real wind_n0_mps = 0.0 "Northward wind at MSL [m/s] (wind = direction air moves toward)";
  parameter Real wind_e0_mps = 0.0 "Eastward wind at MSL [m/s]";
  parameter Real wind_n_slope = 0.0 "Northward wind gradient with altitude [1/s]";
  parameter Real wind_e_slope = 0.0 "Eastward wind gradient with altitude [1/s]";
  parameter Real earth_omega = Constants.omega_e "Earth sidereal rotation rate [rad/s] (0 for non-rotating)";
  parameter Real use_spherical_earth = 0.0 "0 = WGS-84 ellipsoid, 1 = spherical Earth (r_sphere)";
  parameter Real gravity_j2_scale = 1.0 "1 = J2 gravity, 0 = inverse-square 1/r^2";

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
  Real C_nb[3, 3];
  Real v_rel_eci[3];
  Real wind_ned[3];
  Real wind_eci[3];
  Real v_rel_b[3];

  // Extension hook provided by atmospheric subclasses (principal diagonal inertia)
  Real J_body[3] "Principal moments of inertia {Ixx, Iyy, Izz} [kg*m^2]";

equation
  // Geodesy & rotating-atmosphere kinematics
  r_ecef = Geodesy.eciToECEFRate(r_eci, time, earth_omega);
  lla = Geodesy.ecefToLLASelect(r_ecef, use_spherical_earth);
  lat_deg = lla[1] * Constants.rad2deg;
  lon_deg = lla[2] * Constants.rad2deg;
  alt_m = lla[3];

  C_in = Geodesy.nedToECIDCM(lla[1], lla[2] + earth_omega * time);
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

  // Diagonal inertia binding for atmospheric vehicles
  I_mat = [
    J_body[1], 0.0,       0.0;
    0.0,       J_body[2], 0.0;
    0.0,       0.0,       J_body[3]
  ];
end RigidBodyBase6DOF;
