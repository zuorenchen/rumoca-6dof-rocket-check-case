within RocketModel.Plant;
model RigidBody6DOF "Unified 14-state general 6-DoF rigid-body plant for Atmosphere, Orbital, Lunar, and Reentry check-cases"
  extends CoreRigidBody6DOF;
  import Constants = RocketModel.Constants;
  import Quat = RocketModel.Math.Quat;
  import Geodesy = RocketModel.Environment.Geodesy;
  import GravityJ2 = RocketModel.Environment.GravityJ2;
  import EO = RocketModel.Environment.EarthOrientation;
  import GravityHarmonics = RocketModel.Environment.GravityHarmonics;
  import TB = RocketModel.Environment.ThirdBodyEphemeris;
  import MET = RocketModel.Environment.ThermosphereMET;
  import US76 = RocketModel.Environment.USStandardAtmosphere1976;
  import Aero = RocketModel.Vehicle.Aero;

  // Replaceable vehicle parameter package for staged variable-mass propulsion (prop_mode = 1)
  replaceable package Vehicle = RocketModel.Generated.VehicleNESC
    constrainedby RocketModel.Generated.VehicleBase;

  // ---------------------------------------------------------------------------
  // Scalar indicator functions (prevent Rumoca 0.11.1 compile-time constant
  // folding of top-level `if <parameter>` without introducing residual stages)
  // ---------------------------------------------------------------------------
  function indEq0 "1.0 if mode < 0.5 else 0.0"
    input Real mode;
    output Real w;
  algorithm
    w := if mode < 0.5 then 1.0 else 0.0;
  end indEq0;

  function indEq1 "1.0 if 0.5 <= mode < 1.5 else 0.0"
    input Real mode;
    output Real w;
  algorithm
    w := if (mode >= 0.5 and mode < 1.5) then 1.0 else 0.0;
  end indEq1;

  function indEq2 "1.0 if 1.5 <= mode < 2.5 else 0.0"
    input Real mode;
    output Real w;
  algorithm
    w := if (mode >= 1.5 and mode < 2.5) then 1.0 else 0.0;
  end indEq2;

  function indGe1 "1.0 if mode >= 0.5 else 0.0"
    input Real mode;
    output Real w;
  algorithm
    w := if mode >= 0.5 then 1.0 else 0.0;
  end indGe1;

  function atmosOrbActive "Select constant density (mode=1) or MET dynamic atmosphere (mode=2)"
    input Real a_mode;
    input Real rho_c;
    input Real alt;
    input Real lat_r;
    input Real lon_r;
    input Real gast;
    input Real sun_ra;
    input Real sun_dec;
    input Real jd_utc;
    input Real f107_d;
    input Real f107_m;
    input Real ap_idx;
    output Real out[2];
  algorithm
    out := if a_mode > 1.5
      then MET.state(alt, lat_r, lon_r, gast, sun_ra, sun_dec, jd_utc, f107_d, f107_m, ap_idx)
      else {0.0, rho_c};
  end atmosOrbActive;

  function atmosOrbSelect "Select off (mode=0), constant (mode=1), or MET (mode=2) orbital atmosphere"
    input Real a_mode;
    input Real rho_c;
    input Real alt;
    input Real lat_r;
    input Real lon_r;
    input Real gast;
    input Real sun_ra;
    input Real sun_dec;
    input Real jd_utc;
    input Real f107_d;
    input Real f107_m;
    input Real ap_idx;
    output Real out[2];
  algorithm
    out := if a_mode < 0.5
      then {0.0, 0.0}
      else atmosOrbActive(a_mode, rho_c, alt, lat_r, lon_r, gast, sun_ra, sun_dec, jd_utc, f107_d, f107_m, ap_idx);
  end atmosOrbSelect;

  function brickVeff "Clamp airspeed at 0.5 ft/s per NESC brick_aero.dml"
    input Real tas;
    output Real v_eff;
  protected
    Real vmin;
  algorithm
    vmin := 0.5 * Constants.ft2m;
    v_eff := if tas < vmin then vmin else tas;
  end brickVeff;

  // ---------------------------------------------------------------------------
  // Scalarized control & staging inputs (N_U = 9, matching RocketPlant6DOF)
  // ---------------------------------------------------------------------------
  input Real stage1_cmd = 0.0 "Stage 1 firing flag [0..1]";
  input Real stage2_cmd = 0.0 "Stage 2 firing flag [0..1]";
  input Real staged_cmd = 0.0 "0 = Stage 1 attached, 1 = Stage 1 jettisoned";
  input Real F_ctrl_bx = 0.0 "External force body X [N]";
  input Real F_ctrl_by = 0.0 "External force body Y [N]";
  input Real F_ctrl_bz = 0.0 "External force body Z [N]";
  input Real M_ctrl_bx = 0.0 "External torque body X [N*m]";
  input Real M_ctrl_by = 0.0 "External torque body Y [N*m]";
  input Real M_ctrl_bz = 0.0 "External torque body Z [N*m]";

  // ---------------------------------------------------------------------------
  // Top-level subsystem selectors (all runtime parameters)
  // ---------------------------------------------------------------------------
  parameter Real env_mode = 0.0 "0 = Earth atmos (US76/J2), 1 = Earth orbital (IAU/GEM/MET), 2 = central-body space/Lunar hook";
  parameter Real aero_mode = 0.0 "0 = off, 1 = isotropic drag + damping, 2 = NESC rocket aero, 3 = lifting-body hook";
  parameter Real prop_mode = 0.0 "0 = constant mass + full 3x3 I, 1 = variable-mass staged rocket + jet damping";

  // ---------------------------------------------------------------------------
  // Environment parameters
  // ---------------------------------------------------------------------------
  parameter Real mu_central = Constants.mu "Central-body gravitational parameter GM [m^3/s^2]";
  parameter Real earth_omega = Constants.omega_e "Earth sidereal rotation rate [rad/s] (0 = non-rotating)";
  parameter Real use_spherical_earth = 0.0 "0 = WGS-84 ellipsoid, 1 = spherical Earth";
  parameter Real gravity_j2_scale = 1.0 "1 = J2 gravity, 0 = inverse-square 1/r^2";
  parameter Real wind_n0_mps = 0.0 "Northward wind at MSL [m/s]";
  parameter Real wind_e0_mps = 0.0 "Eastward wind at MSL [m/s]";
  parameter Real wind_n_slope = 0.0 "Northward wind gradient with altitude [1/s]";
  parameter Real wind_e_slope = 0.0 "Eastward wind gradient with altitude [1/s]";

  parameter Real grav_order = 0.0 "Orbital harmonics order: 0 = 1/r^2, 4 = 4x4, 8 = 8x8";
  parameter Real use_third_body = 0.0 "0 = off, 1 = Sun + Moon third-body perturbation";
  parameter Real use_grav_gradient = 0.0 "0 = off, 1 = spherical central-body gravity-gradient torque";
  parameter Real atmos_mode = 0.0 "Orbital atmosphere: 0 = off, 1 = constant rho_fixed, 2 = MET dynamic";
  parameter Real rho_fixed = Constants.rho_fixed_orb6a "Fixed density for atmos_mode=1 [kg/m^3]";
  parameter Real f107 = 128.8 "Daily solar flux F10.7 [sfu]";
  parameter Real f107_bar = 128.8 "162-day mean solar flux F10.7_bar [sfu]";
  parameter Real ap = 15.7 "Geomagnetic Ap index";
  parameter Real jd_utc0 = Constants.jd_epoch_nesc_orb "Initial UTC Julian Date";
  parameter Real leap_s = Constants.leap_s_nesc_orb "TAI - UTC leap seconds [s]";
  parameter Real dut1 = Constants.dut1_nesc_orb "UT1 - UTC [s]";

  // ---------------------------------------------------------------------------
  // Constant-mass body & full symmetric 3x3 inertia tensor (NASA Vol. II Eq. 3)
  // ---------------------------------------------------------------------------
  parameter Real mass_kg = Constants.slug2kg "Constant body mass [kg] (used when prop_mode=0)";
  parameter Real Ixx = 3.6 * Constants.slug2kg * Constants.ft2m * Constants.ft2m "Ixx [kg*m^2]";
  parameter Real Iyy = 3.6 * Constants.slug2kg * Constants.ft2m * Constants.ft2m "Iyy [kg*m^2]";
  parameter Real Izz = 3.6 * Constants.slug2kg * Constants.ft2m * Constants.ft2m "Izz [kg*m^2]";
  parameter Real Ixy = 0.0 "Product Ixy [kg*m^2] (negated off-diagonal)";
  parameter Real Iyz = 0.0 "Product Iyz [kg*m^2] (negated off-diagonal)";
  parameter Real Izx = 0.0 "Product Izx [kg*m^2] (negated off-diagonal)";

  // ---------------------------------------------------------------------------
  // Aerodynamic parameters
  // ---------------------------------------------------------------------------
  parameter Real S_ref_m2 = 0.1963495 * Constants.ft2m * Constants.ft2m "Reference area [m^2]";
  parameter Real CD = 0.0 "Drag coefficient (aero_mode=1)";
  parameter Real b_span_m = 0.33333 * Constants.ft2m "Reference span [m] (aero_mode=1 damping)";
  parameter Real c_bar_m = 0.66667 * Constants.ft2m "Reference chord [m] (aero_mode=1 damping)";
  parameter Real Clp = 0.0 "Roll damping derivative";
  parameter Real Cmq = 0.0 "Pitch damping derivative";
  parameter Real Cnr = 0.0 "Yaw damping derivative";
  parameter Real use_smooth_aero = 0.0 "0 = exact NESC tables, 1 = smooth C-inf surrogate";

  // ---------------------------------------------------------------------------
  // Variable-mass staged rocket parameters (prop_mode=1)
  // ---------------------------------------------------------------------------
  parameter Real m_start = Constants.slug2kg "Initial mass state [kg]";
  parameter Real k_jet = Vehicle.k_jet "Exhaust angular-momentum loss fraction";

  // ---------------------------------------------------------------------------
  // Optional body-fixed sensor offset (Lunar Cases 9/9a/9b ready)
  // ---------------------------------------------------------------------------
  parameter Real r_sensor_b[3] = {0.0, 0.0, 0.0} "Sensor offset from CM in body frame [m]";

  // ---------------------------------------------------------------------------
  // 14th continuous state (slot 13): mass (constant when prop_mode=0)
  // ---------------------------------------------------------------------------
  Real m(start = m_start, fixed = true) "Active vehicle mass [kg]";

  // ---------------------------------------------------------------------------
  // Shared SI telemetry outputs covering Atmos + Orbital + Sensor check-cases
  // ---------------------------------------------------------------------------
  output Real r_ecef[3] "ECEF position [m]";
  output Real v_ned[3] "Earth-relative velocity in local NED [m/s]";
  output Real lat_rad "Geodetic latitude [rad]";
  output Real lon_rad "Geodetic longitude [rad]";
  output Real lat_deg "Geodetic latitude [deg]";
  output Real lon_deg "Geodetic longitude [deg]";
  output Real alt_m "Geodetic altitude MSL [m]";
  output Real g_earth_eci[3] "Central-body gravitation in inertial frame [m/s^2]";
  output Real g_3b_eci[3] "Third-body gravitational perturbation in inertial frame [m/s^2]";
  output Real local_grav_m_s2 "Local gravitation magnitude [m/s^2]";
  output Real euler_rpy_deg[3] "3-2-1 Euler angles wrt NED {roll, pitch, yaw} [deg]";
  output Real euler_lvlh_rad[3] "3-2-1 Euler angles wrt LVLH {roll, pitch, yaw} [rad]";
  output Real T_K "Ambient temperature [K]";
  output Real P_Pa "Ambient pressure [Pa]";
  output Real rho_kg_m3 "Ambient density [kg/m^3]";
  output Real a_sound_m_s "Speed of sound [m/s]";
  output Real tas_m_s "Air-relative speed [m/s]";
  output Real mach "Mach number";
  output Real qbar_Pa "Dynamic pressure [Pa]";
  output Real alpha_deg "Angle of attack [deg]";
  output Real beta_deg "Sideslip angle [deg]";
  output Real F_aero_b[3] "Aerodynamic body force [N]";
  output Real M_aero_b[3] "Aerodynamic body moment [N*m]";
  output Real M_aero_cm_b[3] "Aerodynamic body moment about CM [N*m]";
  output Real a_drag_eci[3] "Aerodynamic drag acceleration in inertial frame [m/s^2]";
  output Real tau_gg_b[3] "Gravity-gradient torque in body frame [N*m]";
  output Real F_thrust_x "Axial thrust force [N]";
  output Real J_diag[3] "Active diagonal moments of inertia [kg*m^2]";
  output Real dxcg_fwd "CM offset forward of MRC [m]";
  output Real H_body_out[3] "Body angular momentum I*omega [kg*m^2/s]";
  output Real r_sensor_eci[3] "Offset sensor inertial position [m]";
  output Real v_sensor_eci[3] "Offset sensor inertial velocity [m/s]";

protected
  // Runtime scalar weights (0.0 or 1.0)
  Real w_e0; Real w_e1; Real w_e2;
  Real w_a1; Real w_a2;
  Real w_p0; Real w_p1;

  // Atmospheric Earth intermediates
  Real r_ef_a[3];
  Real lla_a[3];
  Real C_in[3, 3];
  Real C_nb[3, 3];
  Real wind_ned[3];
  Real wind_eci[3];
  Real v_fe_eci[3];
  Real v_rel_eci_a[3];
  Real g_a[3];

  // Orbital Earth intermediates
  Real NP[3, 3];
  Real gast;
  Real M_rnp[3, 3];
  Real r_ef_o[3];
  Real lla_o[3];
  Real radec[2];
  Real atm_o[2];
  Real pole_o[3];
  Real v_atm_o[3];
  Real v_rel_eci_o[3];
  Real g_o[3];
  Real g3b_o[3];
  Real g_s[3];

  // Unified intermediates
  Real lla[3];
  Real C_il[3, 3];
  Real v_rel_eci[3];
  Real v_rel_b[3];
  Real F_drag_eci[3];
  Real F_iso_b[3];
  Real F_iso_eci[3];
  Real M_damp_b[3];
  Real F_rkt_b[3];
  Real M_rkt_b[3];
  Real v_eff;
  Real r_b[3];
  Real ang[3];
  Real w_cross_rs[3];

  // Propulsion / variable-mass intermediates
  Real mdot_s1_nom; Real mdot_s2_nom; Real T1_eff; Real T2_eff;
  Real F_thr_raw; Real mdot_raw; Real mdot_pos;
  Real dm1; Real dm2; Real f1_m; Real f2_m;
  Real ixx1; Real iyy1; Real ixx2; Real iyy2;
  Real J_prop[3]; Real Jdot_prop[3]; Real Jdot_diag[3];
  Real xcg1; Real xcg2; Real dxcg_prop;
  Real jet_term[3];

equation
  // Runtime indicator weights
  w_e0 = indEq0(env_mode);
  w_e1 = indEq1(env_mode);
  w_e2 = indEq2(env_mode);
  w_a1 = indEq1(aero_mode);
  w_a2 = indEq2(aero_mode);
  w_p1 = indGe1(prop_mode);
  w_p0 = 1.0 - w_p1;

  // 1) Earth atmospheric environment (env_mode = 0)
  r_ef_a = Geodesy.eciToECEFRate(r_eci, time, earth_omega);
  lla_a = Geodesy.ecefToLLASelect(r_ef_a, use_spherical_earth);
  C_in = Geodesy.nedToECIDCM(lla_a[1], lla_a[2] + earth_omega * time);
  wind_ned = {wind_n0_mps + wind_n_slope * lla_a[3], wind_e0_mps + wind_e_slope * lla_a[3], 0.0};
  wind_eci = C_in * wind_ned;
  v_fe_eci = Geodesy.airRelativeVelocityECIRate(r_eci, v_eci, earth_omega);
  v_ned = w_e0 * (transpose(C_in) * v_fe_eci);
  v_rel_eci_a = v_fe_eci - wind_eci;
  g_a = GravityJ2.accelECIModal(r_eci, mu_central, gravity_j2_scale);

  // 2) Earth orbital environment (env_mode = 1, direct JD expressions of `time`)
  NP = EO.nutationPrecessionMatrix(jd_utc0 + (leap_s + 32.184 + time) / 86400.0);
  gast = EO.gastRad(jd_utc0 + (dut1 + time) / 86400.0, jd_utc0 + (leap_s + 32.184 + time) / 86400.0);
  M_rnp = EO.mat3Mul(EO.rzMat(gast), NP);
  r_ef_o = M_rnp * r_eci;
  lla_o = Geodesy.ecefToLLAEllipsoid(r_ef_o, Constants.inv_f_orb);
  g_o = GravityHarmonics.accelECISelect(r_eci, M_rnp, mu_central, grav_order);
  g3b_o = use_third_body * TB.sunMoonAccelECI(r_eci, jd_utc0 + (leap_s + 32.184 + time) / 86400.0);
  radec = TB.sunRaDecTOD(jd_utc0 + (leap_s + 32.184 + time) / 86400.0);
  atm_o = atmosOrbSelect(
    w_e1 * atmos_mode,
    rho_fixed, lla_o[3], lla_o[1], lla_o[2], gast,
    radec[1], radec[2], jd_utc0 + time / 86400.0, f107, f107_bar, ap);
  pole_o = {NP[3, 1], NP[3, 2], NP[3, 3]};
  v_atm_o = Constants.omega_e_orb * {
    pole_o[2] * r_eci[3] - pole_o[3] * r_eci[2],
    pole_o[3] * r_eci[1] - pole_o[1] * r_eci[3],
    pole_o[1] * r_eci[2] - pole_o[2] * r_eci[1]
  };
  v_rel_eci_o = v_eci - v_atm_o;

  // Space / Lunar central-body inverse-square hook (env_mode = 2, extended in Phase 4)
  g_s = GravityHarmonics.accelInverseSquare(r_eci, mu_central);

  // 3) Linear blend by exact binary weights (0.0 or 1.0)
  r_ecef = w_e0 * r_ef_a + w_e1 * r_ef_o + w_e2 * r_eci;
  lla = w_e0 * lla_a + w_e1 * lla_o;
  lat_rad = lla[1];
  lon_rad = lla[2];
  lat_deg = lla[1] * Constants.rad2deg;
  lon_deg = lla[2] * Constants.rad2deg;
  alt_m = lla[3];
  v_rel_eci = w_e0 * v_rel_eci_a + w_e1 * v_rel_eci_o;
  v_rel_b = transpose(C_ib) * v_rel_eci;

  g_earth_eci = w_e0 * g_a + w_e1 * g_o + w_e2 * g_s;
  g_3b_eci = w_e1 * g3b_o;
  g_eci = g_earth_eci + g_3b_eci;
  local_grav_m_s2 = sqrt(g_eci[1] * g_eci[1] + g_eci[2] * g_eci[2] + g_eci[3] * g_eci[3]);

  T_K = w_e0 * US76.temperature(lla_a[3]) + w_e1 * atm_o[1];
  P_Pa = w_e0 * US76.pressure(lla_a[3]);
  rho_kg_m3 = w_e0 * US76.density(lla_a[3]) + w_e1 * atm_o[2];
  a_sound_m_s = w_e0 * US76.speedOfSound(lla_a[3]);

  tas_m_s = sqrt(v_rel_b[1] * v_rel_b[1] + v_rel_b[2] * v_rel_b[2] + v_rel_b[3] * v_rel_b[3]);
  mach = w_e0 * US76.machNumber(tas_m_s, lla_a[3]);
  qbar_Pa = 0.5 * rho_kg_m3 * tas_m_s * tas_m_s;

  // Attitude telemetry relative to NED and LVLH
  C_nb = transpose(C_in) * C_ib;
  euler_rpy_deg = Quat.dcmToEuler321Deg(C_nb);
  C_il = Quat.lvlhToECIDCM(r_eci, v_eci);
  euler_lvlh_rad = Quat.dcmToEuler321Rad(transpose(C_il) * C_ib);

  // 4) Propulsion & variable mass properties (active when prop_mode >= 0.5)
  mdot_s1_nom = Vehicle.s1_thrust_n / (Vehicle.s1_isp_s * Constants.g0_prop);
  mdot_s2_nom = Vehicle.s2_thrust_n / (Vehicle.s2_isp_s * Constants.g0_prop);
  T1_eff = max(Vehicle.s1_thrust_n - Vehicle.s1_nozzle_area_m2 * P_Pa, 0.0);
  T2_eff = max(Vehicle.s2_thrust_n - Vehicle.s2_nozzle_area_m2 * P_Pa, 0.0);
  F_thr_raw = T1_eff * stage1_cmd + T2_eff * stage2_cmd;
  mdot_raw = mdot_s1_nom * stage1_cmd + mdot_s2_nom * stage2_cmd;
  F_thrust_x = w_p1 * F_thr_raw;
  mdot_pos = w_p1 * mdot_raw;

  dm1 = Vehicle.s1_m_full - Vehicle.s1_m_empty;
  dm2 = Vehicle.s2_m_full - Vehicle.s2_m_empty;
  f1_m = (m - Vehicle.s1_m_empty) / dm1;
  f2_m = (m - Vehicle.s2_m_empty) / dm2;
  ixx1 = Vehicle.s1_ixx_empty + (Vehicle.s1_ixx_full - Vehicle.s1_ixx_empty) * f1_m;
  iyy1 = Vehicle.s1_iyy_empty + (Vehicle.s1_iyy_full - Vehicle.s1_iyy_empty) * f1_m;
  ixx2 = Vehicle.s2_ixx_empty + (Vehicle.s2_ixx_full - Vehicle.s2_ixx_empty) * f2_m;
  iyy2 = Vehicle.s2_iyy_empty + (Vehicle.s2_iyy_full - Vehicle.s2_iyy_empty) * f2_m;

  J_prop = {
    if noEvent(staged_cmd > 0.5) then ixx2 else ixx1,
    if noEvent(staged_cmd > 0.5) then iyy2 else iyy1,
    if noEvent(staged_cmd > 0.5) then iyy2 else iyy1
  };
  Jdot_prop = {
    -mdot_raw * (if noEvent(staged_cmd > 0.5) then (Vehicle.s2_ixx_full - Vehicle.s2_ixx_empty) / dm2 else (Vehicle.s1_ixx_full - Vehicle.s1_ixx_empty) / dm1),
    -mdot_raw * (if noEvent(staged_cmd > 0.5) then (Vehicle.s2_iyy_full - Vehicle.s2_iyy_empty) / dm2 else (Vehicle.s1_iyy_full - Vehicle.s1_iyy_empty) / dm1),
    -mdot_raw * (if noEvent(staged_cmd > 0.5) then (Vehicle.s2_iyy_full - Vehicle.s2_iyy_empty) / dm2 else (Vehicle.s1_iyy_full - Vehicle.s1_iyy_empty) / dm1)
  };
  J_diag = w_p0 * {Ixx, Iyy, Izz} + w_p1 * J_prop;
  Jdot_diag = w_p1 * Jdot_prop;

  xcg1 = Vehicle.s1_xcg_empty + (Vehicle.s1_xcg_full - Vehicle.s1_xcg_empty) * f1_m;
  xcg2 = Vehicle.s2_xcg_empty + (Vehicle.s2_xcg_full - Vehicle.s2_xcg_empty) * f2_m;
  dxcg_prop = if noEvent(staged_cmd > 0.5) then Vehicle.s2_xmrc - xcg2 else Vehicle.s1_xmrc - xcg1;
  dxcg_fwd = w_p1 * dxcg_prop;

  mass_inst = w_p0 * mass_kg + w_p1 * m;
  I_mat = [
     J_diag[1],   -w_p0 * Ixy, -w_p0 * Izx;
    -w_p0 * Ixy,   J_diag[2],  -w_p0 * Iyz;
    -w_p0 * Izx,  -w_p0 * Iyz,  J_diag[3]
  ];

  // 5) Aerodynamics (0 = off, 1 = isotropic drag + damping, 2 = NESC rocket, 3 = lifting-body hook)
  ang = Aero.aeroAnglesDeg(v_rel_b);
  alpha_deg = ang[1];
  beta_deg = ang[2];

  F_iso_eci = (-0.5 * rho_kg_m3 * S_ref_m2 * CD * tas_m_s) * v_rel_eci;
  F_iso_b = transpose(C_ib) * F_iso_eci;
  v_eff = brickVeff(tas_m_s);
  M_damp_b = w_e0 * {
    qbar_Pa * S_ref_m2 * b_span_m * (b_span_m / (2.0 * v_eff)) * Clp * omega_b[1],
    qbar_Pa * S_ref_m2 * c_bar_m * (c_bar_m / (2.0 * v_eff)) * Cmq * omega_b[2],
    qbar_Pa * S_ref_m2 * b_span_m * (b_span_m / (2.0 * v_eff)) * Cnr * omega_b[3]
  };
  F_rkt_b = Aero.aeroForceBody(v_rel_b, qbar_Pa, use_smooth_aero);
  M_rkt_b = Aero.aeroMomentCmBody(v_rel_b, qbar_Pa, F_rkt_b, dxcg_fwd, use_smooth_aero);

  F_aero_b = w_a1 * F_iso_b + w_a2 * F_rkt_b;
  M_aero_b = w_a1 * M_damp_b + w_a2 * M_rkt_b;
  M_aero_cm_b = M_aero_b;
  F_drag_eci = C_ib * F_aero_b;
  a_drag_eci = F_drag_eci / mass_inst;

  // 6) Forces & moments bound to CoreRigidBody6DOF
  jet_term = {
    (1.0 - k_jet) * Jdot_diag[1] * omega_b[1],
    (1.0 - k_jet) * Jdot_diag[2] * omega_b[2],
    (1.0 - k_jet) * Jdot_diag[3] * omega_b[3]
  };
  F_tot_b = F_aero_b + {F_thrust_x + F_ctrl_bx, F_ctrl_by, F_ctrl_bz};
  r_b = transpose(C_ib) * r_eci;
  tau_gg_b = use_grav_gradient * GravityHarmonics.gravityGradientTorqueBody(r_b, I_mat, mu_central);
  M_net_b = M_aero_b + tau_gg_b + {M_ctrl_bx, M_ctrl_by, M_ctrl_bz} - jet_term;
  H_body_out = H_body;

  // 7) Offset sensor kinematics (Lunar Cases 9/9a/9b ready)
  w_cross_rs = {
    omega_b[2] * r_sensor_b[3] - omega_b[3] * r_sensor_b[2],
    omega_b[3] * r_sensor_b[1] - omega_b[1] * r_sensor_b[3],
    omega_b[1] * r_sensor_b[2] - omega_b[2] * r_sensor_b[1]
  };
  r_sensor_eci = r_eci + C_ib * r_sensor_b;
  v_sensor_eci = v_eci + C_ib * w_cross_rs;

  // 8) Mass depletion ODE (zero when prop_mode = 0)
  der(m) = -mdot_pos;
end RigidBody6DOF;
