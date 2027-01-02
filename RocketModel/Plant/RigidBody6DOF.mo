within RocketModel.Plant;
model RigidBody6DOF "Hybrid 6-DoF rigid-body plant: compile-time heavy modules + runtime lightweight toggles"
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
  import LunarG = RocketModel.Environment.LunarGravity8x8;

  // Replaceable vehicle parameter package for staged variable-mass propulsion (enable_propulsion = true)
  replaceable package Vehicle = RocketModel.Generated.VehicleNESC
    constrainedby RocketModel.Generated.VehicleBase;

  // ---------------------------------------------------------------------------
  // Compile-time structural switches (strip heavy modules per build target)
  // ---------------------------------------------------------------------------
  parameter Boolean enable_earth_atmos = true "Compile Earth WGS-84/US76/J2/wind-shear environment";
  parameter Boolean enable_earth_orbital = true "Compile IAU-76/80/82, GEM-T1 4x4/8x8, 3rd-body & MET thermosphere";
  parameter Boolean enable_propulsion = true "Compile 14th mass state, staged rocket thrust, jet damping & rocket aero";
  parameter Boolean enable_lunar_env = false "Phase 4 hook: compile Moon MI/PA, DE440 & GRAIL harmonics";
  parameter Boolean enable_hl20_aero = false "Phase 4 hook: compile NASA-TM-107580 HL-20 aero database";

  // ---------------------------------------------------------------------------
  // Scalar indicator functions (prevent Rumoca 0.11.1 compile-time constant
  // folding of runtime `parameter Real` mode selectors in equation sections)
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

  function indEq3 "1.0 if 2.5 <= mode < 3.5 else 0.0"
    input Real mode;
    output Real w;
  algorithm
    w := if (mode >= 2.5 and mode < 3.5) then 1.0 else 0.0;
  end indEq3;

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

  function lunarThirdBodyAccel "Exact point-mass third-body acceleration from Sun or Earth in MI [m/s^2]"
    input Real r_mi[3];
    input Real rb_mi[3];
    input Real mu_b;
    output Real a_mi[3];
  protected
    Real d[3];
    Real d2; Real inv_d3;
    Real rb2; Real inv_rb3;
  algorithm
    d := {rb_mi[1] - r_mi[1], rb_mi[2] - r_mi[2], rb_mi[3] - r_mi[3]};
    d2 := d[1] * d[1] + d[2] * d[2] + d[3] * d[3];
    rb2 := rb_mi[1] * rb_mi[1] + rb_mi[2] * rb_mi[2] + rb_mi[3] * rb_mi[3];
    inv_d3 := if d2 > 1.0 then 1.0 / (d2 * sqrt(d2)) else 0.0;
    inv_rb3 := if rb2 > 1.0 then 1.0 / (rb2 * sqrt(rb2)) else 0.0;
    a_mi := {
      mu_b * (d[1] * inv_d3 - rb_mi[1] * inv_rb3),
      mu_b * (d[2] * inv_d3 - rb_mi[2] * inv_rb3),
      mu_b * (d[3] * inv_d3 - rb_mi[3] * inv_rb3)
    };
  end lunarThirdBodyAccel;

  // ---------------------------------------------------------------------------
  // Scalarized control & staging inputs
  // ---------------------------------------------------------------------------
  input Real stage1_cmd = 0.0 if enable_propulsion "Stage 1 firing flag [0..1]";
  input Real stage2_cmd = 0.0 if enable_propulsion "Stage 2 firing flag [0..1]";
  input Real staged_cmd = 0.0 if enable_propulsion "0 = Stage 1 attached, 1 = Stage 1 jettisoned";
  input Real F_ctrl_bx = 0.0 "External force body X [N]";
  input Real F_ctrl_by = 0.0 "External force body Y [N]";
  input Real F_ctrl_bz = 0.0 "External force body Z [N]";
  input Real M_ctrl_bx = 0.0 "External torque body X [N*m]";
  input Real M_ctrl_by = 0.0 "External torque body Y [N*m]";
  input Real M_ctrl_bz = 0.0 "External torque body Z [N*m]";
  input Real CL_hl20_in = 0.0 if enable_hl20_aero "HL-20 stability-axis lift coefficient";
  input Real CD_hl20_in = 0.0 if enable_hl20_aero "HL-20 stability-axis drag coefficient";
  input Real CY_hl20_in = 0.0 if enable_hl20_aero "HL-20 body-axis side-force coefficient";
  input Real CR_hl20_in = 0.0 if enable_hl20_aero "HL-20 body-axis roll moment coefficient about MRC";
  input Real CM_hl20_in = 0.0 if enable_hl20_aero "HL-20 body-axis pitch moment coefficient about MRC";
  input Real CN_hl20_in = 0.0 if enable_hl20_aero "HL-20 body-axis yaw moment coefficient about MRC";
  input Real q_mp0 = 1.0 if enable_lunar_env "MI-to-PAM quaternion w";
  input Real q_mp1 = 0.0 if enable_lunar_env "MI-to-PAM quaternion x";
  input Real q_mp2 = 0.0 if enable_lunar_env "MI-to-PAM quaternion y";
  input Real q_mp3 = 0.0 if enable_lunar_env "MI-to-PAM quaternion z";
  input Real r_sun_mi_x = 0.0 if enable_lunar_env "Sun position wrt Moon in MI [m]";
  input Real r_sun_mi_y = 0.0 if enable_lunar_env "Sun position wrt Moon in MI [m]";
  input Real r_sun_mi_z = 0.0 if enable_lunar_env "Sun position wrt Moon in MI [m]";
  input Real r_earth_mi_x = 0.0 if enable_lunar_env "Earth position wrt Moon in MI [m]";
  input Real r_earth_mi_y = 0.0 if enable_lunar_env "Earth position wrt Moon in MI [m]";
  input Real r_earth_mi_z = 0.0 if enable_lunar_env "Earth position wrt Moon in MI [m]";
  input Real g_ext_mi_x = 0.0 if enable_lunar_env "External MI gravity delta (e.g., GRAIL 320x320 - PM) [m/s^2]";
  input Real g_ext_mi_y = 0.0 if enable_lunar_env "External MI gravity delta [m/s^2]";
  input Real g_ext_mi_z = 0.0 if enable_lunar_env "External MI gravity delta [m/s^2]";

  // ---------------------------------------------------------------------------
  // Runtime subsystem selectors (lightweight toggles within compiled modules)
  // ---------------------------------------------------------------------------
  parameter Real env_mode = 0.0 "0 = Earth atmos, 1 = Earth orbital, 2 = central-body space/Lunar";
  parameter Real aero_mode = 0.0 "0 = off, 1 = isotropic drag + damping, 2 = NESC rocket aero, 3 = HL-20";
  parameter Real prop_mode = 0.0 "0 = constant mass + full 3x3 I, 1 = variable-mass staged rocket + jet damping";

  // ---------------------------------------------------------------------------
  // Environment parameters (conditional on compiled heavy modules)
  // ---------------------------------------------------------------------------
  parameter Real mu_central = Constants.mu "Central-body gravitational parameter GM [m^3/s^2]";
  parameter Real earth_omega = Constants.omega_e if enable_earth_atmos "Earth sidereal rotation rate [rad/s]";
  parameter Real use_spherical_earth = 0.0 if enable_earth_atmos "0 = WGS-84 ellipsoid, 1 = spherical Earth";
  parameter Real gravity_j2_scale = 1.0 if enable_earth_atmos "1 = J2 gravity, 0 = inverse-square 1/r^2";
  parameter Real wind_n0_mps = 0.0 if enable_earth_atmos "Northward wind at MSL [m/s]";
  parameter Real wind_e0_mps = 0.0 if enable_earth_atmos "Eastward wind at MSL [m/s]";
  parameter Real wind_n_slope = 0.0 if enable_earth_atmos "Northward wind gradient with altitude [1/s]";
  parameter Real wind_e_slope = 0.0 if enable_earth_atmos "Eastward wind gradient with altitude [1/s]";

  parameter Real grav_order = 0.0 if enable_earth_orbital "Orbital harmonics order: 0 = 1/r^2, 4 = 4x4, 8 = 8x8";
  parameter Real use_third_body = 0.0 if enable_earth_orbital "0 = off, 1 = Sun + Moon third-body perturbation";
  parameter Real use_grav_gradient = 0.0 "0 = off, 1 = spherical central-body gravity-gradient torque";
  parameter Real atmos_mode = 0.0 if enable_earth_orbital "Orbital atmosphere: 0 = off, 1 = constant rho_fixed, 2 = MET";
  parameter Real rho_fixed = Constants.rho_fixed_orb6a if enable_earth_orbital "Fixed density for atmos_mode=1 [kg/m^3]";
  parameter Real f107 = 128.8 if enable_earth_orbital "Daily solar flux F10.7 [sfu]";
  parameter Real f107_bar = 128.8 if enable_earth_orbital "162-day mean solar flux F10.7_bar [sfu]";
  parameter Real ap = 15.7 if enable_earth_orbital "Geomagnetic Ap index";
  parameter Real jd_utc0 = Constants.jd_epoch_nesc_orb if enable_earth_orbital "Initial UTC Julian Date";
  parameter Real leap_s = Constants.leap_s_nesc_orb if enable_earth_orbital "TAI - UTC leap seconds [s]";
  parameter Real dut1 = Constants.dut1_nesc_orb if enable_earth_orbital "UT1 - UTC [s]";

  parameter Real lunar_grav_order = 0.0 if enable_lunar_env "Lunar gravity order: 0 = point mass, 8 = GRAIL 8x8";
  parameter Real lunar_use_third_body = 0.0 if enable_lunar_env "0 = off, 1 = Sun + Earth DE440 third-body";
  parameter Real mu_earth_de440 = Constants.mu_earth_de440 if enable_lunar_env "DE440 Earth GM [m^3/s^2]";
  parameter Real mu_sun_de440 = Constants.mu_sun_de440 if enable_lunar_env "DE440 Sun GM [m^3/s^2]";
  parameter Real r_moon_iau_m = Constants.r_moon_iau if enable_lunar_env "IAU 2015 lunar sphere radius [m]";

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
  parameter Real use_smooth_aero = 0.0 if enable_propulsion "0 = exact NESC tables, 1 = smooth C-inf surrogate";
  parameter Real dxcg_fwd_m = 0.0 if enable_hl20_aero "CM offset forward of MRC (X_mrc - X_cg) [m]";

  // ---------------------------------------------------------------------------
  // Variable-mass staged rocket parameters (enable_propulsion = true)
  // ---------------------------------------------------------------------------
  parameter Real m_start = Constants.slug2kg if enable_propulsion "Initial mass state [kg]";
  parameter Real k_jet = Vehicle.k_jet if enable_propulsion "Exhaust angular-momentum loss fraction";

  // ---------------------------------------------------------------------------
  // Optional body-fixed sensor offset (Lunar Cases 9/9a/9b ready)
  // ---------------------------------------------------------------------------
  parameter Real r_sensor_b[3] = {0.0, 0.0, 0.0} "Sensor offset from CM in body frame [m]";

  // ---------------------------------------------------------------------------
  // Optional 14th continuous state: mass (compiled out when enable_propulsion=false)
  // ---------------------------------------------------------------------------
  Real m(start = m_start, fixed = true) if enable_propulsion "Active vehicle mass [kg]";

  // ---------------------------------------------------------------------------
  // Shared SI telemetry outputs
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
  Real w_a1; Real w_a2; Real w_a3;
  Real w_p0; Real w_p1;
  Real zero3[3];

  // Conditional atmospheric Earth intermediates
  Real r_ef_a[3] if enable_earth_atmos;
  Real lla_a[3] if enable_earth_atmos;
  Real C_in[3, 3] if enable_earth_atmos;
  Real C_nb[3, 3] if enable_earth_atmos;
  Real wind_ned[3] if enable_earth_atmos;
  Real wind_eci[3] if enable_earth_atmos;
  Real v_fe_eci[3] if enable_earth_atmos;
  Real v_ned_a[3] if enable_earth_atmos;
  Real v_rel_eci_a[3] if enable_earth_atmos;
  Real g_a[3] if enable_earth_atmos;
  Real T_a if enable_earth_atmos;
  Real P_a if enable_earth_atmos;
  Real rho_a if enable_earth_atmos;
  Real a_sound_a if enable_earth_atmos;
  Real mach_a if enable_earth_atmos;

  // Conditional orbital Earth intermediates
  Real NP[3, 3] if enable_earth_orbital;
  Real gast if enable_earth_orbital;
  Real M_rnp[3, 3] if enable_earth_orbital;
  Real r_ef_o[3] if enable_earth_orbital;
  Real lla_o[3] if enable_earth_orbital;
  Real radec[2] if enable_earth_orbital;
  Real atm_o[2] if enable_earth_orbital;
  Real pole_o[3] if enable_earth_orbital;
  Real v_atm_o[3] if enable_earth_orbital;
  Real v_rel_eci_o[3] if enable_earth_orbital;
  Real g_o[3] if enable_earth_orbital;
  Real g3b_o[3] if enable_earth_orbital;

  // Space/Lunar inverse-square fallback
  Real g_s[3];

  // Unified intermediates
  Real r_ef_a_sel[3]; Real r_ef_o_sel[3];
  Real lla_a_sel[3]; Real lla_o_sel[3];
  Real v_rel_a_sel[3]; Real v_rel_o_sel[3];
  Real g_a_sel[3]; Real g_o_sel[3]; Real g3b_o_sel[3];
  Real T_a_sel; Real T_o_sel;
  Real rho_a_sel; Real rho_o_sel;

  Real lla[3];
  Real C_il[3, 3];
  Real v_rel_eci[3];
  Real v_rel_b[3];
  Real F_drag_eci[3];
  Real F_iso_b[3];
  Real F_iso_eci[3];
  Real M_damp_b[3];
  Real F_rkt_b_sel[3];
  Real M_rkt_b_sel[3];
  Real v_eff;
  Real r_b[3];
  Real ang[3];
  Real w_cross_rs[3];

  // Conditional propulsion / variable-mass intermediates
  Real mdot_s1_nom if enable_propulsion;
  Real mdot_s2_nom if enable_propulsion;
  Real T1_eff if enable_propulsion;
  Real T2_eff if enable_propulsion;
  Real F_thr_raw if enable_propulsion;
  Real mdot_raw if enable_propulsion;
  Real dm1 if enable_propulsion;
  Real dm2 if enable_propulsion;
  Real f1_m if enable_propulsion;
  Real f2_m if enable_propulsion;
  Real ixx1 if enable_propulsion;
  Real iyy1 if enable_propulsion;
  Real ixx2 if enable_propulsion;
  Real iyy2 if enable_propulsion;
  Real J_prop[3] if enable_propulsion;
  Real Jdot_prop[3] if enable_propulsion;
  Real xcg1 if enable_propulsion;
  Real xcg2 if enable_propulsion;
  Real dxcg_prop if enable_propulsion;
  Real F_rkt_b[3] if enable_propulsion;
  Real M_rkt_b[3] if enable_propulsion;
  Real jet_term[3];

  // Conditional HL-20 aero intermediates (enable_hl20_aero = true)
  Real alpha_r_hl20 if enable_hl20_aero;
  Real qS_hl20 if enable_hl20_aero;
  Real F_hl20_b[3] if enable_hl20_aero;
  Real M_hl20_b[3] if enable_hl20_aero;
  Real F_hl20_sel[3];
  Real M_hl20_sel[3];

  // Conditional lunar intermediates (enable_lunar_env = true)
  Real M_mi_to_pam[3, 3] if enable_lunar_env;
  Real r_pam_l[3] if enable_lunar_env;
  Real r_pam_mag_l if enable_lunar_env;
  Real lla_l[3] if enable_lunar_env;
  Real g_sun_l[3] if enable_lunar_env;
  Real g_earth_l[3] if enable_lunar_env;
  Real g_l_sel[3];
  Real g3b_l_sel[3];
  Real r_pam_sel[3];
  Real lla_l_sel[3];

equation
  zero3 = {0.0, 0.0, 0.0};
  w_e0 = indEq0(env_mode);
  w_e1 = indEq1(env_mode);
  w_e2 = indEq2(env_mode);
  w_a1 = indEq1(aero_mode);
  w_a2 = indEq2(aero_mode);
  w_a3 = indEq3(aero_mode);
  w_p1 = indGe1(prop_mode);
  w_p0 = 1.0 - w_p1;

  // 1) Earth atmospheric environment (compile-time gated)
  if enable_earth_atmos then
    r_ef_a = Geodesy.eciToECEFRate(r_eci, time, earth_omega);
    lla_a = Geodesy.ecefToLLASelect(r_ef_a, use_spherical_earth);
    C_in = Geodesy.nedToECIDCM(lla_a[1], lla_a[2] + earth_omega * time);
    wind_ned = {wind_n0_mps + wind_n_slope * lla_a[3], wind_e0_mps + wind_e_slope * lla_a[3], 0.0};
    wind_eci = C_in * wind_ned;
    v_fe_eci = Geodesy.airRelativeVelocityECIRate(r_eci, v_eci, earth_omega);
    v_ned_a = transpose(C_in) * v_fe_eci;
    v_rel_eci_a = v_fe_eci - wind_eci;
    g_a = GravityJ2.accelECIModal(r_eci, mu_central, gravity_j2_scale);
    T_a = US76.temperature(lla_a[3]);
    P_a = US76.pressure(lla_a[3]);
    rho_a = US76.density(lla_a[3]);
    a_sound_a = US76.speedOfSound(lla_a[3]);
    mach_a = US76.machNumber(tas_m_s, lla_a[3]);
    C_nb = transpose(C_in) * C_ib;

    r_ef_a_sel = r_ef_a;
    lla_a_sel = lla_a;
    v_ned = w_e0 * v_ned_a;
    v_rel_a_sel = v_rel_eci_a;
    g_a_sel = g_a;
    T_a_sel = T_a;
    P_Pa = w_e0 * P_a;
    rho_a_sel = rho_a;
    a_sound_m_s = w_e0 * a_sound_a;
    mach = w_e0 * mach_a;
    euler_rpy_deg = Quat.dcmToEuler321Deg(C_nb);
  end if;
  if not enable_earth_atmos then
    r_ef_a_sel = zero3;
    lla_a_sel = zero3;
    v_ned = zero3;
    v_rel_a_sel = zero3;
    g_a_sel = zero3;
    T_a_sel = 0.0;
    P_Pa = 0.0;
    rho_a_sel = 0.0;
    a_sound_m_s = 0.0;
    mach = 0.0;
    euler_rpy_deg = zero3;
  end if;

  // 2) Earth orbital environment (compile-time gated; strips IAU-1980 & GEM-T1 when false)
  if enable_earth_orbital then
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

    r_ef_o_sel = r_ef_o;
    lla_o_sel = lla_o;
    v_rel_o_sel = v_rel_eci_o;
    g_o_sel = g_o;
    g3b_o_sel = g3b_o;
    T_o_sel = atm_o[1];
    rho_o_sel = atm_o[2];
  end if;
  if not enable_earth_orbital then
    r_ef_o_sel = zero3;
    lla_o_sel = zero3;
    v_rel_o_sel = zero3;
    g_o_sel = zero3;
    g3b_o_sel = zero3;
    T_o_sel = 0.0;
    rho_o_sel = 0.0;
  end if;

  // Space / Lunar central-body environment (env_mode = 2)
  g_s = GravityHarmonics.accelInverseSquare(r_eci, mu_central);
  if enable_lunar_env then
    M_mi_to_pam = Quat.toDCM({q_mp0, q_mp1, q_mp2, q_mp3});
    r_pam_l = M_mi_to_pam * r_eci;
    r_pam_mag_l = sqrt(r_pam_l[1] * r_pam_l[1] + r_pam_l[2] * r_pam_l[2] + r_pam_l[3] * r_pam_l[3]);
    lla_l = {
      asin(max(-1.0, min(1.0, r_pam_l[3] / max(r_pam_mag_l, 1.0)))),
      atan2(r_pam_l[2], r_pam_l[1]),
      r_pam_mag_l - r_moon_iau_m
    };
    g_sun_l = lunarThirdBodyAccel(r_eci, {r_sun_mi_x, r_sun_mi_y, r_sun_mi_z}, mu_sun_de440);
    g_earth_l = lunarThirdBodyAccel(r_eci, {r_earth_mi_x, r_earth_mi_y, r_earth_mi_z}, mu_earth_de440);
    g_l_sel = LunarG.accelMI(r_eci, M_mi_to_pam, mu_central, lunar_grav_order) + {g_ext_mi_x, g_ext_mi_y, g_ext_mi_z};
    g3b_l_sel = lunar_use_third_body * (g_sun_l + g_earth_l);
    r_pam_sel = r_pam_l;
    lla_l_sel = lla_l;
  end if;
  if not enable_lunar_env then
    g_l_sel = g_s;
    g3b_l_sel = zero3;
    r_pam_sel = r_eci;
    lla_l_sel = zero3;
  end if;

  // 3) Blend active environment (exact 0.0 / 1.0 weights)
  r_ecef = w_e0 * r_ef_a_sel + w_e1 * r_ef_o_sel + w_e2 * r_pam_sel;
  lla = w_e0 * lla_a_sel + w_e1 * lla_o_sel + w_e2 * lla_l_sel;
  lat_rad = lla[1];
  lon_rad = lla[2];
  lat_deg = lla[1] * Constants.rad2deg;
  lon_deg = lla[2] * Constants.rad2deg;
  alt_m = lla[3];
  v_rel_eci = w_e0 * v_rel_a_sel + w_e1 * v_rel_o_sel;
  v_rel_b = transpose(C_ib) * v_rel_eci;

  g_earth_eci = w_e0 * g_a_sel + w_e1 * g_o_sel + w_e2 * g_l_sel;
  g_3b_eci = w_e1 * g3b_o_sel + w_e2 * g3b_l_sel;
  g_eci = g_earth_eci + g_3b_eci;
  local_grav_m_s2 = sqrt(g_eci[1] * g_eci[1] + g_eci[2] * g_eci[2] + g_eci[3] * g_eci[3]);

  T_K = w_e0 * T_a_sel + w_e1 * T_o_sel;
  rho_kg_m3 = w_e0 * rho_a_sel + w_e1 * rho_o_sel;

  tas_m_s = sqrt(v_rel_b[1] * v_rel_b[1] + v_rel_b[2] * v_rel_b[2] + v_rel_b[3] * v_rel_b[3]);
  qbar_Pa = 0.5 * rho_kg_m3 * tas_m_s * tas_m_s;

  // LVLH attitude telemetry
  C_il = Quat.lvlhToECIDCM(r_eci, v_eci);
  euler_lvlh_rad = Quat.dcmToEuler321Rad(transpose(C_il) * C_ib);

  // 4) Propulsion, variable mass, & NESC rocket aero (compile-time gated)
  if enable_propulsion then
    mdot_s1_nom = Vehicle.s1_thrust_n / (Vehicle.s1_isp_s * Constants.g0_prop);
    mdot_s2_nom = Vehicle.s2_thrust_n / (Vehicle.s2_isp_s * Constants.g0_prop);
    T1_eff = max(Vehicle.s1_thrust_n - Vehicle.s1_nozzle_area_m2 * P_Pa, 0.0);
    T2_eff = max(Vehicle.s2_thrust_n - Vehicle.s2_nozzle_area_m2 * P_Pa, 0.0);
    F_thr_raw = T1_eff * stage1_cmd + T2_eff * stage2_cmd;
    mdot_raw = mdot_s1_nom * stage1_cmd + mdot_s2_nom * stage2_cmd;
    F_thrust_x = w_p1 * F_thr_raw;
    der(m) = -w_p1 * mdot_raw;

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
    jet_term = w_p1 * {
      (1.0 - k_jet) * Jdot_prop[1] * omega_b[1],
      (1.0 - k_jet) * Jdot_prop[2] * omega_b[2],
      (1.0 - k_jet) * Jdot_prop[3] * omega_b[3]
    };

    xcg1 = Vehicle.s1_xcg_empty + (Vehicle.s1_xcg_full - Vehicle.s1_xcg_empty) * f1_m;
    xcg2 = Vehicle.s2_xcg_empty + (Vehicle.s2_xcg_full - Vehicle.s2_xcg_empty) * f2_m;
    dxcg_prop = if noEvent(staged_cmd > 0.5) then Vehicle.s2_xmrc - xcg2 else Vehicle.s1_xmrc - xcg1;
    dxcg_fwd = w_p1 * dxcg_prop;
    mass_inst = w_p0 * mass_kg + w_p1 * m;

    F_rkt_b = Aero.aeroForceBody(v_rel_b, qbar_Pa, use_smooth_aero);
    M_rkt_b = Aero.aeroMomentCmBody(v_rel_b, qbar_Pa, F_rkt_b, dxcg_fwd, use_smooth_aero);
    F_rkt_b_sel = F_rkt_b;
    M_rkt_b_sel = M_rkt_b;
  end if;
  if not enable_propulsion then
    F_thrust_x = 0.0;
    J_diag = {Ixx, Iyy, Izz};
    jet_term = zero3;
    if enable_hl20_aero then
      dxcg_fwd = dxcg_fwd_m;
    end if;
    if not enable_hl20_aero then
      dxcg_fwd = 0.0;
    end if;
    mass_inst = mass_kg;
    F_rkt_b_sel = zero3;
    M_rkt_b_sel = zero3;
  end if;

  I_mat = [
     J_diag[1],   -w_p0 * Ixy, -w_p0 * Izx;
    -w_p0 * Ixy,   J_diag[2],  -w_p0 * Iyz;
    -w_p0 * Izx,  -w_p0 * Iyz,  J_diag[3]
  ];

  // 5) Aerodynamics (0 = off, 1 = isotropic drag + damping, 2 = rocket aero, 3 = HL-20)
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

  if enable_hl20_aero then
    alpha_r_hl20 = ang[1] * Constants.deg2rad;
    qS_hl20 = qbar_Pa * S_ref_m2;
    F_hl20_b = {
      qS_hl20 * (CL_hl20_in * sin(alpha_r_hl20) - CD_hl20_in * cos(alpha_r_hl20)),
      qS_hl20 * CY_hl20_in,
      qS_hl20 * (-CL_hl20_in * cos(alpha_r_hl20) - CD_hl20_in * sin(alpha_r_hl20))
    };
    // r_mrc/cm = {-dxcg_fwd_m, 0, 0}; cross(r_mrc/cm, F) = {0, dxcg_fwd_m * Fz, -dxcg_fwd_m * Fy}
    M_hl20_b = {
      qS_hl20 * b_span_m * CR_hl20_in,
      qS_hl20 * c_bar_m * CM_hl20_in + dxcg_fwd_m * F_hl20_b[3],
      qS_hl20 * b_span_m * CN_hl20_in - dxcg_fwd_m * F_hl20_b[2]
    };
    F_hl20_sel = F_hl20_b;
    M_hl20_sel = M_hl20_b;
  end if;
  if not enable_hl20_aero then
    F_hl20_sel = zero3;
    M_hl20_sel = zero3;
  end if;

  F_aero_b = w_a1 * F_iso_b + w_a2 * F_rkt_b_sel + w_a3 * F_hl20_sel;
  M_aero_b = w_a1 * M_damp_b + w_a2 * M_rkt_b_sel + w_a3 * M_hl20_sel;
  M_aero_cm_b = M_aero_b;
  F_drag_eci = C_ib * F_aero_b;
  a_drag_eci = F_drag_eci / mass_inst;

  // 6) Forces & moments bound to CoreRigidBody6DOF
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
end RigidBody6DOF;
