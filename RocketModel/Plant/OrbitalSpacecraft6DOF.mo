within RocketModel.Plant;
model OrbitalSpacecraft6DOF "Minimal 13-state orbital 6-DoF spacecraft plant covering all 26 NESC orbital check-cases"
  extends CoreRigidBody6DOF;
  import Constants = RocketModel.Constants;
  import Quat = RocketModel.Math.Quat;
  import Geodesy = RocketModel.Environment.Geodesy;
  import EO = RocketModel.Environment.EarthOrientation;
  import GravityHarmonics = RocketModel.Environment.GravityHarmonics;
  import TB = RocketModel.Environment.ThirdBodyEphemeris;
  import MET = RocketModel.Environment.ThermosphereMET;

  function atmosActive "Select constant density (mode=1) or MET dynamic atmosphere (mode=2)"
    input Real atmos_mode;
    input Real rho_fixed;
    input Real alt_m;
    input Real lat_rad;
    input Real lon_rad;
    input Real gast_rad;
    input Real sun_ra_rad;
    input Real sun_dec_rad;
    input Real jd_utc;
    input Real f107;
    input Real f107_bar;
    input Real ap;
    output Real out[2];
  algorithm
    out := if atmos_mode > 1.5
      then MET.state(alt_m, lat_rad, lon_rad, gast_rad, sun_ra_rad, sun_dec_rad, jd_utc, f107, f107_bar, ap)
      else {0.0, rho_fixed};
  end atmosActive;

  function atmosSelect "Select off (mode=0), constant (mode=1), or MET (mode=2) atmosphere"
    input Real atmos_mode;
    input Real rho_fixed;
    input Real alt_m;
    input Real lat_rad;
    input Real lon_rad;
    input Real gast_rad;
    input Real sun_ra_rad;
    input Real sun_dec_rad;
    input Real jd_utc;
    input Real f107;
    input Real f107_bar;
    input Real ap;
    output Real out[2];
  algorithm
    out := if atmos_mode < 0.5
      then {0.0, 0.0}
      else atmosActive(atmos_mode, rho_fixed, alt_m, lat_rad, lon_rad, gast_rad, sun_ra_rad, sun_dec_rad, jd_utc, f107, f107_bar, ap);
  end atmosSelect;

  // External control wrench inputs (scalar inputs for CasADi/JAX N_U = 6)
  input Real F_ctrl_bx = 0.0 "External force body X [N]";
  input Real F_ctrl_by = 0.0 "External force body Y [N]";
  input Real F_ctrl_bz = 0.0 "External force body Z [N]";
  input Real M_ctrl_bx = 0.0 "External torque body X [N*m]";
  input Real M_ctrl_by = 0.0 "External torque body Y [N*m]";
  input Real M_ctrl_bz = 0.0 "External torque body Z [N*m]";

  // Spacecraft mass & full inertia tensor (NASA Vol. II Eq. 3 sign convention)
  parameter Real mass_kg = 400000.0 "Spacecraft mass [kg] (ISS default)";
  parameter Real Ixx = 1.02e8 "Ixx [kg*m^2]";
  parameter Real Iyy = 0.91e8 "Iyy [kg*m^2]";
  parameter Real Izz = 1.64e8 "Izz [kg*m^2]";
  parameter Real Ixy = 6.96e6 "Product Ixy [kg*m^2] (negated in off-diagonal)";
  parameter Real Iyz = -5.90e5 "Product Iyz [kg*m^2] (negated in off-diagonal)";
  parameter Real Izx = 5.48e6 "Product Izx [kg*m^2] (negated in off-diagonal)";

  // Aerodynamic drag parameters
  parameter Real S_ref_m2 = 1400.0 "Drag reference area [m^2]";
  parameter Real CD = 0.0 "Drag coefficient (0 disables drag)";

  // Perturbation model toggles
  parameter Real grav_order = 0.0 "0 = inverse-square, 4 = 4x4, 8 = 8x8";
  parameter Real use_third_body = 0.0 "0 = off, 1 = Sun + Moon";
  parameter Real use_grav_gradient = 0.0 "0 = off, 1 = spherical central-body GG torque";

  // Atmosphere parameters
  parameter Real atmos_mode = 0.0 "0 = off, 1 = constant rho_fixed, 2 = MET dynamic";
  parameter Real rho_fixed = Constants.rho_fixed_orb6a "Fixed density for atmos_mode=1 [kg/m^3]";
  parameter Real f107 = 128.8 "Daily solar flux F10.7 [sfu]";
  parameter Real f107_bar = 128.8 "162-day mean solar flux F10.7_bar [sfu]";
  parameter Real ap = 15.7 "Geomagnetic Ap index";

  // Reference epoch parameters (NESC orbital default = 2007/324:00:00:00 UTC)
  parameter Real jd_utc0 = Constants.jd_epoch_nesc_orb "Initial UTC Julian Date";
  parameter Real leap_s = Constants.leap_s_nesc_orb "TAI - UTC leap seconds [s]";
  parameter Real dut1 = Constants.dut1_nesc_orb "UT1 - UTC [s]";

  // SI telemetry outputs
  output Real r_ecef[3] "ECEF position [m]";
  output Real lat_rad "Geodetic latitude [rad]";
  output Real lon_rad "Geodetic longitude [rad]";
  output Real alt_m "Geodetic altitude MSL [m]";
  output Real g_earth_eci[3] "Earth gravitation in J2000 ECI [m/s^2]";
  output Real g_3b_eci[3] "Sun+Moon 3rd-body acceleration in J2000 ECI [m/s^2]";
  output Real T_K "Ambient thermospheric temperature [K]";
  output Real rho_kg_m3 "Ambient atmospheric density [kg/m^3]";
  output Real a_drag_eci[3] "Aerodynamic drag acceleration in ECI [m/s^2]";
  output Real tau_gg_b[3] "Gravity-gradient torque in body frame [N*m]";
  output Real euler_lvlh_rad[3] "3-2-1 Euler angles wrt LVLH {roll, pitch, yaw} [rad]";
  output Real H_body_out[3] "Body angular momentum I*omega [kg*m^2/s]";

protected
  Real gast;
  Real NP[3, 3];
  Real M_rnp[3, 3];
  Real lla[3];
  Real radec[2];
  Real atm[2];
  Real pole_eci[3];
  Real v_atm_eci[3];
  Real v_rel_eci[3];
  Real v_rel_mag;
  Real F_drag_eci[3];
  Real F_drag_b[3];
  Real C_il[3, 3];
  Real r_b[3];

equation
  mass_inst = mass_kg;
  I_mat = [
     Ixx, -Ixy, -Izx;
    -Ixy,  Iyy, -Iyz;
    -Izx, -Iyz,  Izz
  ];

  // Time scales & Earth orientation (J2000 -> TOD -> ECEF)
  // Pass Julian dates directly as functions of `time` so Rumoca keeps zero residual equations.
  NP = EO.nutationPrecessionMatrix(jd_utc0 + (leap_s + 32.184 + time) / 86400.0);
  gast = EO.gastRad(jd_utc0 + (dut1 + time) / 86400.0, jd_utc0 + (leap_s + 32.184 + time) / 86400.0);
  M_rnp = EO.mat3Mul(EO.rzMat(gast), NP);
  r_ecef = M_rnp * r_eci;

  // Geodetic coordinates using Table 73 orbital ellipsoid (1/f = 298.3)
  lla = Geodesy.ecefToLLAEllipsoid(r_ecef, Constants.inv_f_orb);
  lat_rad = lla[1];
  lon_rad = lla[2];
  alt_m = lla[3];

  // Gravity & third-body perturbations
  g_earth_eci = GravityHarmonics.accelECISelect(r_eci, M_rnp, Constants.mu_orb, grav_order);
  g_3b_eci = use_third_body * TB.sunMoonAccelECI(r_eci, jd_utc0 + (leap_s + 32.184 + time) / 86400.0);
  g_eci = g_earth_eci + g_3b_eci;

  // Thermosphere (MET / constant / off)
  radec = TB.sunRaDecTOD(jd_utc0 + (leap_s + 32.184 + time) / 86400.0);
  atm = atmosSelect(
    atmos_mode, rho_fixed, alt_m, lat_rad, lon_rad, gast,
    radec[1], radec[2], jd_utc0 + time / 86400.0, f107, f107_bar, ap);
  T_K = atm[1];
  rho_kg_m3 = atm[2];

  // Drag relative to atmosphere co-rotating about true-of-date pole
  pole_eci = {NP[3, 1], NP[3, 2], NP[3, 3]};
  v_atm_eci = Constants.omega_e_orb * {
    pole_eci[2] * r_eci[3] - pole_eci[3] * r_eci[2],
    pole_eci[3] * r_eci[1] - pole_eci[1] * r_eci[3],
    pole_eci[1] * r_eci[2] - pole_eci[2] * r_eci[1]
  };
  v_rel_eci = v_eci - v_atm_eci;
  v_rel_mag = sqrt(v_rel_eci[1] * v_rel_eci[1] + v_rel_eci[2] * v_rel_eci[2] + v_rel_eci[3] * v_rel_eci[3]);
  F_drag_eci = (-0.5 * rho_kg_m3 * S_ref_m2 * CD * v_rel_mag) * v_rel_eci;
  a_drag_eci = F_drag_eci / mass_inst;
  F_drag_b = transpose(C_ib) * F_drag_eci;
  F_tot_b = F_drag_b + {F_ctrl_bx, F_ctrl_by, F_ctrl_bz};

  // Spherical central-body gravity-gradient torque & net body moment
  r_b = transpose(C_ib) * r_eci;
  tau_gg_b = use_grav_gradient * GravityHarmonics.gravityGradientTorqueBody(r_b, I_mat, Constants.mu_orb);
  M_net_b = tau_gg_b + {M_ctrl_bx, M_ctrl_by, M_ctrl_bz};

  // Attitude telemetry relative to LVLH
  C_il = Quat.lvlhToECIDCM(r_eci, v_eci);
  euler_lvlh_rad = Quat.dcmToEuler321Rad(transpose(C_il) * C_ib);
  H_body_out = H_body;
end OrbitalSpacecraft6DOF;
