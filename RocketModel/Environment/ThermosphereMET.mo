within RocketModel.Environment;
package ThermosphereMET "Marshall Engineering Thermosphere (Jacchia 1970 / NASA CR-179359) with 10-pt GL quadrature"
  import Constants = RocketModel.Constants;

  constant Real gl_x[10] = {
    -9.7390652851717174e-01, -8.6506336668898454e-01, -6.7940956829902444e-01,
    -4.3339539412924721e-01, -1.4887433898163122e-01,  1.4887433898163122e-01,
     4.3339539412924721e-01,  6.7940956829902444e-01,  8.6506336668898454e-01,
     9.7390652851717174e-01
  };
  constant Real gl_w[10] = {
    6.6671344308688138e-02, 1.4945134915058039e-01, 2.1908636251598201e-01,
    2.6926671930999652e-01, 2.9552422471475281e-01, 2.9552422471475281e-01,
    2.6926671930999652e-01, 2.1908636251598201e-01, 1.4945134915058039e-01,
    6.6671344308688138e-02
  };
  constant Real M_sp[5] = {28.0134, 39.948, 4.0026, 31.9988, 15.9994};
  constant Real alpha_T[5] = {0.0, 0.0, -0.38, 0.0, 0.0};

  function clampLow90 "Clamp altitude lower bound at 90 km"
    input Real z_km;
    output Real z_out;
  algorithm
    z_out := if z_km < 90.0 then 90.0 else z_km;
  end clampLow90;

  function clampHigh2500 "Clamp altitude upper bound at 2500 km"
    input Real z_km;
    output Real z_out;
  algorithm
    z_out := if z_km > 2500.0 then 2500.0 else z_km;
  end clampHigh2500;

  function minVal "Single-conditional min(a, b)"
    input Real a;
    input Real b;
    output Real m;
  algorithm
    m := if a < b then a else b;
  end minVal;

  function maxVal "Single-conditional max(a, b)"
    input Real a;
    input Real b;
    output Real m;
  algorithm
    m := if a > b then a else b;
  end maxVal;

  function zeroAbove2500 "Zero density above 2500 km exosphere cutoff (critical for escape orbits)"
    input Real alt_km;
    input Real rho_val;
    output Real rho_out;
  algorithm
    rho_out := if alt_km > 2500.0 then 0.0 else rho_val;
  end zeroAbove2500;

  function meanMolMass "Jacchia 1970 empirical mean molecular weight M(z) for 90 <= z <= 105 km [g/mol]"
    input Real z_km;
    output Real M;
  protected
    Real dz;
  algorithm
    dz := z_km - 100.0;
    M := 28.15204 + dz * (-8.5586e-2 + dz * (1.2840e-4 + dz * (-1.0056e-5
      + dz * (-1.0210e-5 + dz * (1.5044e-6 + dz * 9.9826e-8)))));
  end meanMolMass;

  function gravKm "Local gravitational acceleration at altitude z_km [m/s^2]"
    input Real z_km;
    output Real g;
  protected
    Real f;
  algorithm
    f := 1.0 + z_km / (Constants.r0_us76 * 1.0e-3);
    g := Constants.g0_us76 / (f * f);
  end gravKm;

  function tempLower "MET temperature profile for 90 <= z <= 125 km [K]"
    input Real z_km;
    input Real Tx;
    output Real T;
  protected
    Real u;
  algorithm
    u := (z_km - 125.0) / 35.0;
    T := Tx + (Tx - 183.0) * (1.9 * u - 1.7 * u * u * u - 0.8 * u * u * u * u);
  end tempLower;

  function tempUpper "MET temperature profile for z > 125 km [K]"
    input Real z_km;
    input Real Tx;
    input Real Tinf;
    output Real T;
  protected
    Real dz;
    Real span;
    Real s;
  algorithm
    dz := z_km - 125.0;
    span := (2.0 / Constants.pi) * (Tinf - Tx);
    s := (1.9 / 35.0) * (Tx - 183.0) / span;
    T := Tx + span * atan(s * dz * (1.0 + 4.5e-6 * dz * dz * sqrt(dz + 1.0e-30)));
  end tempUpper;

  function tempProfile "MET temperature profile T(z_km) [K] across 90..2500 km"
    input Real z_km;
    input Real Tx;
    input Real Tinf;
    output Real T;
  algorithm
    T := if z_km <= 125.0 then tempLower(z_km, Tx) else tempUpper(z_km, Tx, Tinf);
  end tempProfile;

  function dayOfYearFromJD "Gregorian integer day of year DD (1..366) from UTC Julian Date (Fliegel-Van Flandern)"
    input Real jd_utc;
    output Real dd;
  protected
    Real jdn;
    Real l; Real n; Real i; Real j;
    Real y; Real y1; Real jdn_jan1;
  algorithm
    jdn := floor(jd_utc + 0.5);
    l := jdn + 68569.0;
    n := floor(4.0 * l / 146097.0);
    l := l - floor((146097.0 * n + 3.0) / 4.0);
    i := floor(4000.0 * (l + 1.0) / 1461001.0);
    l := l - floor(1461.0 * i / 4.0) + 31.0;
    j := floor(80.0 * l / 2447.0);
    l := floor(j / 11.0);
    y := 100.0 * (n - 49.0) + i + l;
    y1 := y + 4799.0;
    jdn_jan1 := 1.0 + 306.0 + 365.0 * y1 + floor(y1 / 4.0) - floor(y1 / 100.0) + floor(y1 / 400.0) - 32045.0;
    dd := jdn - jdn_jan1 + 1.0;
  end dayOfYearFromJD;

  function exosphericTemp "MET exospheric temperature Tinf [K] (NASA CR-179359 / Jacchia 1970)"
    input Real lat_rad;
    input Real lon_rad;
    input Real gast_rad;
    input Real sun_ra_rad;
    input Real sun_dec_rad;
    input Real jd_utc;
    input Real f107;
    input Real f107_bar;
    input Real ap;
    output Real Tinf;
  protected
    Real Tc;
    Real beta; Real p_lag; Real gamma_lag;
    Real eta; Real theta;
    Real H; Real tau;
    Real sin_th_m; Real cos_eta_m; Real cos3_half_tau;
    Real T_diurnal;
    Real dTg;
    Real dd; Real phi; Real tau_sa; Real dTs;
  algorithm
    Tc := 383.0 + 3.32 * f107_bar + 1.8 * (f107 - f107_bar);
    beta := -37.0 * Constants.deg2rad;
    p_lag := 6.0 * Constants.deg2rad;
    gamma_lag := 43.0 * Constants.deg2rad;
    // Smooth |.| for AD safety at equator/declination crossing
    eta := 0.5 * sqrt((lat_rad - sun_dec_rad) * (lat_rad - sun_dec_rad) + 1.0e-24);
    theta := 0.5 * sqrt((lat_rad + sun_dec_rad) * (lat_rad + sun_dec_rad) + 1.0e-24);
    H := lon_rad + gast_rad - sun_ra_rad;
    tau := H + beta + p_lag * sin(H + gamma_lag);
    sin_th_m := (sin(theta) + 1.0e-30) ^ 2.5;
    cos_eta_m := (cos(eta) + 1.0e-30) ^ 2.5;
    // Smooth periodic identity: |cos(tau/2)|^3 = (0.5 * (1 + cos(tau)))^1.5
    cos3_half_tau := (0.5 * (1.0 + cos(tau)) + 1.0e-30) ^ 1.5;
    T_diurnal := Tc * (1.0 + 0.31 * (sin_th_m + (cos_eta_m - sin_th_m) * cos3_half_tau));
    dTg := ap + 100.0 * (1.0 - exp(-0.08 * ap));
    // Exact NASA CR-179359 MET (Jacchia 1970) TINF semiannual variation:
    // DY = DD / 365.2422 (integer day-of-year from TME), E1..E12 from TINF
    dd := dayOfYearFromJD(jd_utc);
    phi := dd / 365.2422;
    tau_sa := phi + 0.1145 * ((0.5 + 0.5 * sin(2.0 * Constants.pi * phi + 5.9742620)) ^ 2.16 - 0.5);
    dTs := 2.41 + f107_bar * (0.349 + 0.206 * sin(2.0 * Constants.pi * tau_sa + 3.9531708))
      * sin(4.0 * Constants.pi * tau_sa + 4.3214352);
    Tinf := T_diurnal + dTg + dTs;
  end exosphericTemp;

  function state "Compute {T_K, rho_kg_m3} from MET model (returns rho = 0 above 2500 km)"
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
  protected
    Real alt_km;
    Real z_safe;
    Real Tinf;
    Real Tx;
    Real T105;
    Real Tz;
    Real M90;
    Real M105;
    Real M0;
    Real R_star;
    Real I_bar;
    Real mid; Real half; Real zq;
    Real rho105;
    Real invM_diff;
    Real rho_sp105[5];
    Real z_mid; Real z_top;
    Real I_unit1; Real I_unit2; Real I_tot;
    Real rho_sum;
    Real z_hi_active;
  algorithm
    alt_km := alt_m * 1.0e-3;
    z_safe := clampHigh2500(clampLow90(alt_km));
    Tinf := exosphericTemp(lat_rad, lon_rad, gast_rad, sun_ra_rad, sun_dec_rad, jd_utc, f107, f107_bar, ap);
    Tx := 444.3807 + 0.02385 * Tinf - 392.8292 * exp(-0.0021357 * Tinf);
    T105 := tempLower(105.0, Tx);
    Tz := tempProfile(z_safe, Tx, Tinf);
    M90 := meanMolMass(90.0);
    M105 := meanMolMass(105.0);
    M0 := 28.960;
    R_star := 8.31432;
    // Barometric quadrature over [90, 105] km
    mid := 97.5;
    half := 7.5;
    I_bar := 0.0;
    for k in 1:10 loop
      zq := mid + half * gl_x[k];
      I_bar := I_bar + gl_w[k] * meanMolMass(zq) * gravKm(zq) / (R_star * tempLower(zq, Tx));
    end for;
    I_bar := half * I_bar;
    rho105 := 3.46e-6 * (183.0 / T105) * (M105 / M90) * exp(-I_bar);
    // Species mass densities at 105 km [kg/m^3] (avoids large N_A cancellation)
    invM_diff := 1.0 / M105 - 1.0 / M0;
    rho_sp105 := {
      rho105 * (0.78110 / M0) * M_sp[1],
      rho105 * (0.009343 / M0) * M_sp[2],
      rho105 * (0.00001289 / M0) * M_sp[3],
      rho105 * (0.20955 / M0 - invM_diff) * M_sp[4],
      rho105 * (2.0 * invM_diff) * M_sp[5]
    };
    // Diffusive quadrature splits cleanly at 125 km inflection point
    z_mid := minVal(z_safe, 125.0);
    z_top := maxVal(z_safe, 125.0);
    mid := 0.5 * (105.0 + z_mid);
    half := 0.5 * (z_mid - 105.0);
    I_unit1 := 0.0;
    for k in 1:10 loop
      zq := mid + half * gl_x[k];
      I_unit1 := I_unit1 + gl_w[k] * gravKm(zq) / (R_star * tempLower(zq, Tx));
    end for;
    I_unit1 := half * I_unit1;
    // Second segment [125, z_top] (vanishes automatically when z_top == 125)
    z_hi_active := z_top - 125.0;
    mid := 0.5 * (125.0 + z_top);
    half := 0.5 * z_hi_active;
    I_unit2 := 0.0;
    for k in 1:10 loop
      zq := mid + half * gl_x[k];
      I_unit2 := I_unit2 + gl_w[k] * gravKm(zq) / (R_star * tempUpper(zq, Tx, Tinf));
    end for;
    I_unit2 := half * I_unit2;
    I_tot := I_unit1 + I_unit2;
    rho_sum := 0.0;
    for i in 1:5 loop
      rho_sum := rho_sum + rho_sp105[i] * ((T105 / Tz) ^ (1.0 + alpha_T[i])) * exp(-M_sp[i] * I_tot);
    end for;
    out := {Tz, zeroAbove2500(alt_km, rho_sum)};
  end state;
end ThermosphereMET;
