within RocketModel.Plant;
partial model EarthAtmosphereBase6DOF "Shared Earth-rotating atmospheric 13-state base (WGS-84/spherical, J2/1/r^2, NED/Euler, airspeed, qbar)"
  extends CoreRigidBody6DOF;
  import Constants = RocketModel.Constants;
  import Quat = RocketModel.Math.Quat;
  import GravityJ2 = RocketModel.Environment.GravityJ2;
  import Geodesy = RocketModel.Environment.Geodesy;

  // Shared geodesy & gravitation parameters
  parameter Real earth_omega = Constants.omega_e "Earth sidereal rotation rate [rad/s] (0 for non-rotating)";
  parameter Real use_spherical_earth = 0.0 "0 = WGS-84 ellipsoid, 1 = spherical Earth (r_sphere)";
  parameter Real gravity_j2_scale = 1.0 "1 = J2 gravity, 0 = inverse-square 1/r^2";

  // Shared telemetry outputs (SI units)
  output Real r_ecef[3] "ECEF position [m]";
  output Real v_ned[3] "Earth-relative velocity in local NED [m/s]";
  output Real lat_deg "Geodetic latitude [deg]";
  output Real lon_deg "Geodetic longitude [deg]";
  output Real alt_m "Geodetic altitude MSL [m]";
  output Real local_grav_m_s2 "Local gravitation magnitude [m/s^2]";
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
  // Shared kinematics & environment intermediates (subclasses bind wind_ned, T_K, P_Pa, rho_kg_m3, a_sound_m_s, mach, F_aero_b)
  Real lla[3];
  Real C_in[3, 3];
  Real C_nb[3, 3];
  Real wind_ned[3];
  Real wind_eci[3];
  Real v_rel_eci[3];
  Real v_rel_b[3];

equation
  // Geodesy & rotating-Earth kinematics
  r_ecef = Geodesy.eciToECEFRate(r_eci, time, earth_omega);
  lla = Geodesy.ecefToLLASelect(r_ecef, use_spherical_earth);
  lat_deg = lla[1] * Constants.rad2deg;
  lon_deg = lla[2] * Constants.rad2deg;
  alt_m = lla[3];

  C_in = Geodesy.nedToECIDCM(lla[1], lla[2] + earth_omega * time);
  C_nb = transpose(C_in) * C_ib;
  euler_rpy_deg = Quat.dcmToEuler321Deg(C_nb);

  wind_eci = C_in * wind_ned;
  v_ned = transpose(C_in) * Geodesy.airRelativeVelocityECIRate(r_eci, v_eci, earth_omega);
  v_rel_eci = Geodesy.airRelativeVelocityECIRate(r_eci, v_eci, earth_omega) - wind_eci;
  v_rel_b = transpose(C_ib) * v_rel_eci;

  // J2 / inverse-square gravitation
  g_eci = GravityJ2.accelECIModal(r_eci, Constants.mu, gravity_j2_scale);
  local_grav_m_s2 = sqrt(g_eci[1] * g_eci[1] + g_eci[2] * g_eci[2] + g_eci[3] * g_eci[3]);

  // Air data (atmosphere properties and Mach provided by subclasses)
  tas_m_s = sqrt(v_rel_b[1] * v_rel_b[1] + v_rel_b[2] * v_rel_b[2] + v_rel_b[3] * v_rel_b[3]);
  qbar_Pa = 0.5 * rho_kg_m3 * tas_m_s * tas_m_s;
end EarthAtmosphereBase6DOF;
