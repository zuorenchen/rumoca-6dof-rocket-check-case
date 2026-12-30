within RocketModel.Plant;
model RocketPyPlant6DOF "13-state ECI/WGS-84/J2 6-DoF ascent plant parameterized from RocketPy Rocket & Environment"
  extends CoreRigidBody6DOF;
  import Constants = RocketModel.Constants;
  import Quat = RocketModel.Math.Quat;
  import GravityJ2 = RocketModel.Environment.GravityJ2;
  import Geodesy = RocketModel.Environment.Geodesy;
  import US76 = RocketModel.Environment.USStandardAtmosphere1976;
  import Tbl = RocketModel.Vehicle.Table1D;
  import BAero = RocketModel.Vehicle.BarrowmanAero;

  function clampNonNeg "Clamp negative values to zero without generating equation events"
    input Real x;
    output Real y;
  algorithm
    y := if x > 0.0 then x else 0.0;
  end clampNonNeg;

  function safeMach "Compute Mach number guarding against non-positive speed of sound"
    input Real tas;
    input Real a_sound;
    output Real m;
  algorithm
    m := tas / (if a_sound > 1.0 then a_sound else 340.294);
  end safeMach;

  function evalEnvAtmos "Evaluate tabulated RocketPy environment or US76 fallback {T, P, rho, a, wn, we}"
    input Real use_custom;
    input Real alt_m;
    input Real env_alt_min;
    input Real env_alt_max;
    input Real env_inv_dalt;
    input Real T_tab[64];
    input Real P_tab[64];
    input Real rho_tab[64];
    input Real a_tab[64];
    input Real wn_tab[64];
    input Real we_tab[64];
    output Real out[6];
  protected
    Real T_val;
    Real P_val;
    Real rho_val;
    Real a_val;
    Real wn_val;
    Real we_val;
  algorithm
    if use_custom > 0.5 and alt_m <= env_alt_max then
      T_val := Tbl.interp64(alt_m, env_alt_min, env_inv_dalt, T_tab);
      P_val := Tbl.interp64(alt_m, env_alt_min, env_inv_dalt, P_tab);
      rho_val := Tbl.interp64(alt_m, env_alt_min, env_inv_dalt, rho_tab);
      a_val := Tbl.interp64(alt_m, env_alt_min, env_inv_dalt, a_tab);
      wn_val := Tbl.interp64(alt_m, env_alt_min, env_inv_dalt, wn_tab);
      we_val := Tbl.interp64(alt_m, env_alt_min, env_inv_dalt, we_tab);
    else
      T_val := US76.temperature(alt_m);
      P_val := US76.pressure(alt_m);
      rho_val := US76.density(alt_m);
      a_val := US76.speedOfSound(alt_m);
      wn_val := 0.0;
      we_val := 0.0;
    end if;
    out := {T_val, P_val, rho_val, a_val, wn_val, we_val};
  end evalEnvAtmos;

  // Geodesy & gravitation switches
  parameter Real earth_omega = Constants.omega_e "Earth sidereal rotation rate [rad/s]";
  parameter Real use_spherical_earth = 0.0 "0 = WGS-84 ellipsoid, 1 = spherical Earth";
  parameter Real gravity_j2_scale = 1.0 "1 = J2 gravity, 0 = inverse-square 1/r^2";

  // Custom Environment altitude profile tables (64 uniform knots over [env_alt_min, env_alt_max])
  parameter Real use_custom_env = 0.0 "0 = US76 + zero wind, 1 = tabulated RocketPy Environment";
  parameter Real env_alt_min = 0.0 "Minimum altitude of tabulated environment [m MSL]";
  parameter Real env_alt_max = 10000.0 "Maximum altitude of tabulated environment [m MSL]";
  parameter Real env_inv_dalt = 0.0063 "63 / (env_alt_max - env_alt_min) [1/m]";
  parameter Real env_T_tab[64] = fill(288.15, 64) "Tabulated ambient temperature [K]";
  parameter Real env_P_tab[64] = fill(101325.0, 64) "Tabulated ambient pressure [Pa]";
  parameter Real env_rho_tab[64] = fill(1.225, 64) "Tabulated air density [kg/m^3]";
  parameter Real env_a_tab[64] = fill(340.294, 64) "Tabulated speed of sound [m/s]";
  parameter Real env_wn_tab[64] = fill(0.0, 64) "Tabulated northward wind (air moves toward +N) [m/s]";
  parameter Real env_we_tab[64] = fill(0.0, 64) "Tabulated eastward wind (air moves toward +E) [m/s]";

  // Motor & time-varying mass/CM/inertia tables (128 knots for thrust/mdot, 64 knots for mass properties)
  parameter Real mot_t_min = 0.0 "Motor table start time [s]";
  parameter Real mot_inv_dt = 15.75 "63 / (t_burn_end - mot_t_min) [1/s]";
  parameter Real mot_inv_dt128 = 31.75 "127 / (t_burn_end - mot_t_min) [1/s]";
  parameter Real mot_thrust_tab[128] = fill(0.0, 128) "Reference motor thrust T_ref(t) [N]";
  parameter Real mot_mass_tab[64] = fill(10.0, 64) "Instantaneous total vehicle mass m(t) [kg]";
  parameter Real mot_mdot_tab[128] = fill(0.0, 128) "Positive mass depletion rate -dm/dt [kg/s]";
  parameter Real mot_xcm_tab[64] = fill(0.0, 64) "Instantaneous CM position wrt CDM along +x_b nose [m]";
  parameter Real mot_Ixx_cm_tab[64] = fill(0.05, 64) "Roll inertia Ixx about instantaneous CM [kg*m^2]";
  parameter Real mot_Iyy_cm_tab[64] = fill(5.0, 64) "Pitch inertia Iyy about instantaneous CM [kg*m^2]";
  parameter Real mot_Izz_cm_tab[64] = fill(5.0, 64) "Yaw inertia Izz about instantaneous CM [kg*m^2]";
  parameter Real mot_Ixy_cm_tab[64] = fill(0.0, 64) "Off-diagonal I_mat[1,2] about CM [kg*m^2]";
  parameter Real mot_Ixz_cm_tab[64] = fill(0.0, 64) "Off-diagonal I_mat[1,3] about CM [kg*m^2]";
  parameter Real mot_Iyz_cm_tab[64] = fill(0.0, 64) "Off-diagonal I_mat[2,3] about CM [kg*m^2]";
  parameter Real mot_Idot_xx_tab[64] = fill(0.0, 64) "dIxx_cm/dt during burn [kg*m^2/s]";
  parameter Real mot_Idot_yy_tab[64] = fill(0.0, 64) "dIyy_cm/dt during burn [kg*m^2/s]";
  parameter Real mot_Idot_zz_tab[64] = fill(0.0, 64) "dIzz_cm/dt during burn [kg*m^2/s]";

  // Nozzle pressure-thrust, jet-damping & lateral eccentricity scalars (aerospace body: +x nose, +y, +z)
  parameter Real nozzle_x_cdm = -1.0 "Nozzle exit position wrt CDM along +x_b [m]";
  parameter Real nozzle_radius = 0.0 "Nozzle exit radius [m]";
  parameter Real nozzle_area = 0.0 "Nozzle exit area for pressure thrust [m^2]";
  parameter Real nozzle_p_ref = 0.0 "Reference ambient pressure for thrust curve [Pa]";
  parameter Real use_pressure_thrust = 0.0 "1 = include A_exit * (P_ref - P_Pa) during burn";
  parameter Real thrust_ecc_y = 0.0 "Thrust line offset along +y_b [m]";
  parameter Real thrust_ecc_z = 0.0 "Thrust line offset along +z_b [m]";
  parameter Real cp_ecc_y = 0.0 "Aerodynamic CP offset along +y_b [m]";
  parameter Real cp_ecc_z = 0.0 "Aerodynamic CP offset along +z_b [m]";

  // Body axial drag & up to 6 Barrowman aerodynamic surfaces (32 uniform Mach knots)
  parameter Real S_ref = 0.01 "Rocket reference cross-sectional area [m^2]";
  parameter Real aero_mach_min = 0.0 "Mach table start";
  parameter Real aero_inv_dmach = 15.5 "31 / (mach_max - aero_mach_min)";
  parameter Real cd_on_tab[32] = fill(0.45, 32) "Power-on axial drag coefficient CD_on(Mach)";
  parameter Real cd_off_tab[32] = fill(0.45, 32) "Power-off axial drag coefficient CD_off(Mach)";

  parameter Real surf_S[6] = fill(0.0, 6) "Per-surface reference area [m^2] (0 = inactive slot)";
  parameter Real surf_L[6] = fill(0.1, 6) "Per-surface reference length [m]";

  parameter Real s1_cla[32] = fill(0.0, 32); parameter Real s1_xcp[32] = fill(0.0, 32);
  parameter Real s1_clf[32] = fill(0.0, 32); parameter Real s1_cld[32] = fill(0.0, 32);
  parameter Real s2_cla[32] = fill(0.0, 32); parameter Real s2_xcp[32] = fill(0.0, 32);
  parameter Real s2_clf[32] = fill(0.0, 32); parameter Real s2_cld[32] = fill(0.0, 32);
  parameter Real s3_cla[32] = fill(0.0, 32); parameter Real s3_xcp[32] = fill(0.0, 32);
  parameter Real s3_clf[32] = fill(0.0, 32); parameter Real s3_cld[32] = fill(0.0, 32);
  parameter Real s4_cla[32] = fill(0.0, 32); parameter Real s4_xcp[32] = fill(0.0, 32);
  parameter Real s4_clf[32] = fill(0.0, 32); parameter Real s4_cld[32] = fill(0.0, 32);
  parameter Real s5_cla[32] = fill(0.0, 32); parameter Real s5_xcp[32] = fill(0.0, 32);
  parameter Real s5_clf[32] = fill(0.0, 32); parameter Real s5_cld[32] = fill(0.0, 32);
  parameter Real s6_cla[32] = fill(0.0, 32); parameter Real s6_xcp[32] = fill(0.0, 32);
  parameter Real s6_clf[32] = fill(0.0, 32); parameter Real s6_cld[32] = fill(0.0, 32);

  // Scalarized external inputs (N_U = 7: motor state + additive external aero wrench)
  input Real motor_on = 0.0 "Motor active gate [0..1] (switched cleanly at burnout knot)";
  input Real F_aero_ext_bx = 0.0 "Additive external aerodynamic force X in body frame [N]";
  input Real F_aero_ext_by = 0.0 "Additive external aerodynamic force Y in body frame [N]";
  input Real F_aero_ext_bz = 0.0 "Additive external aerodynamic force Z in body frame [N]";
  input Real M_aero_ext_bx = 0.0 "Additive external aerodynamic moment L about CM in body frame [N*m]";
  input Real M_aero_ext_by = 0.0 "Additive external aerodynamic moment M about CM in body frame [N*m]";
  input Real M_aero_ext_bz = 0.0 "Additive external aerodynamic moment N about CM in body frame [N*m]";

  // Telemetry outputs (SI units)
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
  output Real alpha_deg "Total angle of attack [deg]";
  output Real v_rel_b_out[3] "Air-relative velocity in aerospace body frame [m/s]";
  output Real F_thrust_x "Net axial thrust [N]";
  output Real F_drag_nat_x "Native axial drag force along +x_b [N]";
  output Real F_aero_b[3] "Total aerodynamic force in body frame (native + ext) [N]";
  output Real M_aero_cm_b[3] "Total aerodynamic moment about CM in body frame (native + ext) [N*m]";
  output Real mass_kg "Instantaneous total vehicle mass [kg]";
  output Real x_cm_wrt_cdm "Instantaneous CM offset wrt CDM along +x_b [m]";

protected
  Real lla[3];
  Real C_in[3, 3];
  Real C_nb[3, 3];
  Real env_out[6];
  Real wind_ned[3];
  Real wind_eci[3];
  Real v_rel_eci[3];
  Real v_rel_b[3];
  Real omega_e_b[3];
  Real omega_rel_b[3];

  Real v_lat_tot;

  Real mdot_pos;
  Real Ixx_cm; Real Iyy_cm; Real Izz_cm;
  Real Ixy_cm; Real Ixz_cm; Real Iyz_cm;
  Real Idot_xx; Real Idot_yy; Real Idot_zz;
  Real dx_noz;
  Real S_noz_lat; Real S_noz_roll;
  Real thrust_raw;

  Real cd_on; Real cd_off; Real cd_eff;
  Real F_drag_x;
  Real w1[6]; Real w2[6]; Real w3[6]; Real w4[6]; Real w5[6]; Real w6[6];
  Real F_aero_nat[3];
  Real M_aero_nat[3];
  Real M_ecc_b[3];
  Real M_jet_b[3];

equation
  // 1. Geodesy & rotating-Earth kinematics
  r_ecef = Geodesy.eciToECEFRate(r_eci, time, earth_omega);
  lla = Geodesy.ecefToLLASelect(r_ecef, use_spherical_earth);
  lat_deg = lla[1] * Constants.rad2deg;
  lon_deg = lla[2] * Constants.rad2deg;
  alt_m = lla[3];

  C_in = Geodesy.nedToECIDCM(lla[1], lla[2] + earth_omega * time);
  C_nb = transpose(C_in) * C_ib;
  euler_rpy_deg = Quat.dcmToEuler321Deg(C_nb);

  // 2. Atmosphere & wind (custom RocketPy Environment table with US76 fallback above env_alt_max)
  env_out = evalEnvAtmos(
    use_custom_env,
    alt_m,
    env_alt_min,
    env_alt_max,
    env_inv_dalt,
    env_T_tab,
    env_P_tab,
    env_rho_tab,
    env_a_tab,
    env_wn_tab,
    env_we_tab
  );
  T_K = env_out[1];
  P_Pa = env_out[2];
  rho_kg_m3 = env_out[3];
  a_sound_m_s = env_out[4];

  wind_ned = {env_out[5], env_out[6], 0.0};
  wind_eci = C_in * wind_ned;

  v_ned = transpose(C_in) * Geodesy.airRelativeVelocityECIRate(r_eci, v_eci, earth_omega);
  v_rel_eci = Geodesy.airRelativeVelocityECIRate(r_eci, v_eci, earth_omega) - wind_eci;
  v_rel_b = transpose(C_ib) * v_rel_eci;
  v_rel_b_out = v_rel_b;

  omega_e_b = transpose(C_ib) * {0.0, 0.0, earth_omega};
  omega_rel_b = {omega_b[1] - omega_e_b[1], omega_b[2] - omega_e_b[2], omega_b[3] - omega_e_b[3]};

  tas_m_s = sqrt(v_rel_b[1] * v_rel_b[1] + v_rel_b[2] * v_rel_b[2] + v_rel_b[3] * v_rel_b[3]);
  mach = safeMach(tas_m_s, a_sound_m_s);
  qbar_Pa = 0.5 * rho_kg_m3 * tas_m_s * tas_m_s;
  v_lat_tot = sqrt(v_rel_b[2] * v_rel_b[2] + v_rel_b[3] * v_rel_b[3] + 1.0e-24);
  alpha_deg = atan2(v_lat_tot, v_rel_b[1]) * Constants.rad2deg;

  // 3. J2 / inverse-square gravitation
  g_eci = GravityJ2.accelECIModal(r_eci, Constants.mu, gravity_j2_scale);
  local_grav_m_s2 = sqrt(g_eci[1] * g_eci[1] + g_eci[2] * g_eci[2] + g_eci[3] * g_eci[3]);

  // 4. Time-varying mass, CM, inertia tensor about CM, and propulsion
  mass_kg = Tbl.interp64(time, mot_t_min, mot_inv_dt, mot_mass_tab);
  mass_inst = mass_kg;
  mdot_pos = motor_on * Tbl.interp128(time, mot_t_min, mot_inv_dt128, mot_mdot_tab);
  x_cm_wrt_cdm = Tbl.interp64(time, mot_t_min, mot_inv_dt, mot_xcm_tab);

  Ixx_cm = Tbl.interp64(time, mot_t_min, mot_inv_dt, mot_Ixx_cm_tab);
  Iyy_cm = Tbl.interp64(time, mot_t_min, mot_inv_dt, mot_Iyy_cm_tab);
  Izz_cm = Tbl.interp64(time, mot_t_min, mot_inv_dt, mot_Izz_cm_tab);
  Ixy_cm = Tbl.interp64(time, mot_t_min, mot_inv_dt, mot_Ixy_cm_tab);
  Ixz_cm = Tbl.interp64(time, mot_t_min, mot_inv_dt, mot_Ixz_cm_tab);
  Iyz_cm = Tbl.interp64(time, mot_t_min, mot_inv_dt, mot_Iyz_cm_tab);

  I_mat = [
    Ixx_cm, Ixy_cm, Ixz_cm;
    Ixy_cm, Iyy_cm, Iyz_cm;
    Ixz_cm, Iyz_cm, Izz_cm
  ];

  Idot_xx = motor_on * Tbl.interp64(time, mot_t_min, mot_inv_dt, mot_Idot_xx_tab);
  Idot_yy = motor_on * Tbl.interp64(time, mot_t_min, mot_inv_dt, mot_Idot_yy_tab);
  Idot_zz = motor_on * Tbl.interp64(time, mot_t_min, mot_inv_dt, mot_Idot_zz_tab);

  thrust_raw = Tbl.interp128(time, mot_t_min, mot_inv_dt128, mot_thrust_tab)
    + use_pressure_thrust * nozzle_area * (nozzle_p_ref - P_Pa);
  F_thrust_x = motor_on * clampNonNeg(thrust_raw);

  // 5. Native axial drag + Barrowman surfaces + additive external aero wrench
  cd_on = Tbl.interp32(mach, aero_mach_min, aero_inv_dmach, cd_on_tab);
  cd_off = Tbl.interp32(mach, aero_mach_min, aero_inv_dmach, cd_off_tab);
  cd_eff = motor_on * cd_on + (1.0 - motor_on) * cd_off;
  F_drag_x = -0.5 * rho_kg_m3 * tas_m_s * v_rel_b[1] * S_ref * cd_eff;
  F_drag_nat_x = F_drag_x;

  w1 = BAero.surfaceWrench(v_rel_b, omega_rel_b, rho_kg_m3, a_sound_m_s, aero_mach_min, aero_inv_dmach, surf_S[1], surf_L[1], x_cm_wrt_cdm, s1_cla, s1_xcp, s1_clf, s1_cld);
  w2 = BAero.surfaceWrench(v_rel_b, omega_rel_b, rho_kg_m3, a_sound_m_s, aero_mach_min, aero_inv_dmach, surf_S[2], surf_L[2], x_cm_wrt_cdm, s2_cla, s2_xcp, s2_clf, s2_cld);
  w3 = BAero.surfaceWrench(v_rel_b, omega_rel_b, rho_kg_m3, a_sound_m_s, aero_mach_min, aero_inv_dmach, surf_S[3], surf_L[3], x_cm_wrt_cdm, s3_cla, s3_xcp, s3_clf, s3_cld);
  w4 = BAero.surfaceWrench(v_rel_b, omega_rel_b, rho_kg_m3, a_sound_m_s, aero_mach_min, aero_inv_dmach, surf_S[4], surf_L[4], x_cm_wrt_cdm, s4_cla, s4_xcp, s4_clf, s4_cld);
  w5 = BAero.surfaceWrench(v_rel_b, omega_rel_b, rho_kg_m3, a_sound_m_s, aero_mach_min, aero_inv_dmach, surf_S[5], surf_L[5], x_cm_wrt_cdm, s5_cla, s5_xcp, s5_clf, s5_cld);
  w6 = BAero.surfaceWrench(v_rel_b, omega_rel_b, rho_kg_m3, a_sound_m_s, aero_mach_min, aero_inv_dmach, surf_S[6], surf_L[6], x_cm_wrt_cdm, s6_cla, s6_xcp, s6_clf, s6_cld);

  F_aero_nat = {
    F_drag_x + w1[1] + w2[1] + w3[1] + w4[1] + w5[1] + w6[1],
    w1[2] + w2[2] + w3[2] + w4[2] + w5[2] + w6[2],
    w1[3] + w2[3] + w3[3] + w4[3] + w5[3] + w6[3]
  };
  M_aero_nat = {
    w1[4] + w2[4] + w3[4] + w4[4] + w5[4] + w6[4],
    w1[5] + w2[5] + w3[5] + w4[5] + w5[5] + w6[5],
    w1[6] + w2[6] + w3[6] + w4[6] + w5[6] + w6[6]
  };

  F_aero_b = {
    F_aero_nat[1] + F_aero_ext_bx,
    F_aero_nat[2] + F_aero_ext_by,
    F_aero_nat[3] + F_aero_ext_bz
  };
  M_ecc_b = {
    cp_ecc_y * F_aero_b[3] - cp_ecc_z * F_aero_b[2],
    cp_ecc_z * F_aero_b[1] + thrust_ecc_z * F_thrust_x,
    -cp_ecc_y * F_aero_b[1] - thrust_ecc_y * F_thrust_x
  };
  M_aero_cm_b = {
    M_aero_nat[1] + M_aero_ext_bx + cp_ecc_y * F_aero_b[3] - cp_ecc_z * F_aero_b[2],
    M_aero_nat[2] + M_aero_ext_by + cp_ecc_z * F_aero_b[1],
    M_aero_nat[3] + M_aero_ext_bz - cp_ecc_y * F_aero_b[1]
  };

  // 6. Variable-mass jet damping about instantaneous CM: (Idot_cm + mdot_pos * S_noz_cm) * omega_b
  dx_noz = nozzle_x_cdm - x_cm_wrt_cdm;
  S_noz_lat = dx_noz * dx_noz + 0.25 * nozzle_radius * nozzle_radius;
  S_noz_roll = 0.5 * nozzle_radius * nozzle_radius;
  M_jet_b = {
    (Idot_xx + mdot_pos * S_noz_roll) * omega_b[1],
    (Idot_yy + mdot_pos * S_noz_lat) * omega_b[2],
    (Idot_zz + mdot_pos * S_noz_lat) * omega_b[3]
  };

  // 7. Bind CoreRigidBody6DOF hooks
  F_tot_b = {F_thrust_x + F_aero_b[1], F_aero_b[2], F_aero_b[3]};
  M_net_b = {
    M_aero_nat[1] + M_aero_ext_bx + M_ecc_b[1] - M_jet_b[1],
    M_aero_nat[2] + M_aero_ext_by + M_ecc_b[2] - M_jet_b[2],
    M_aero_nat[3] + M_aero_ext_bz + M_ecc_b[3] - M_jet_b[3]
  };
end RocketPyPlant6DOF;
