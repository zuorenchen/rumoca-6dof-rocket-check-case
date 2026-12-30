within RocketModel.Plant;
partial model RigidBodyBase6DOF "Shared US76 atmospheric 13-state 6-DoF base with linear wind shear and diagonal inertia"
  extends EarthAtmosphereBase6DOF;
  import Atmos = RocketModel.Environment.USStandardAtmosphere1976;

  // Linear wind-shear parameters (kept before RocketPlant6DOF's use_smooth_aero)
  parameter Real wind_n0_mps = 0.0 "Northward wind at MSL [m/s] (wind = direction air moves toward)";
  parameter Real wind_e0_mps = 0.0 "Eastward wind at MSL [m/s]";
  parameter Real wind_n_slope = 0.0 "Northward wind gradient with altitude [1/s]";
  parameter Real wind_e_slope = 0.0 "Eastward wind gradient with altitude [1/s]";

protected
  // Extension hook provided by atmospheric subclasses (principal diagonal inertia)
  Real J_body[3] "Principal moments of inertia {Ixx, Iyy, Izz} [kg*m^2]";

equation
  wind_ned = {wind_n0_mps + wind_n_slope * alt_m, wind_e0_mps + wind_e_slope * alt_m, 0.0};

  // US76 atmosphere & Mach
  T_K = Atmos.temperature(alt_m);
  P_Pa = Atmos.pressure(alt_m);
  rho_kg_m3 = Atmos.density(alt_m);
  a_sound_m_s = Atmos.speedOfSound(alt_m);
  mach = Atmos.machNumber(tas_m_s, alt_m);

  // Diagonal inertia binding for atmospheric vehicles
  I_mat = [
    J_body[1], 0.0,       0.0;
    0.0,       J_body[2], 0.0;
    0.0,       0.0,       J_body[3]
  ];
end RigidBodyBase6DOF;
