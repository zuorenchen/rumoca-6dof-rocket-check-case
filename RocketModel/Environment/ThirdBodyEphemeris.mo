within RocketModel.Environment;
package ThirdBodyEphemeris "Analytic solar (Almanac/Meeus) and lunar (ELP-2000 truncated) ephemerides and 3rd-body perturbations"
  import Constants = RocketModel.Constants;
  import EO = RocketModel.Environment.EarthOrientation;

  constant Real au_m = 1.495978707e11 "Astronomical unit [m]";

  // Truncated ELP-2000 / Meeus Ch. 47 lunar terms (16 longitude/distance, 10 latitude)
  constant Real ml_d[16] = {
    0.0, 2.0, 2.0, 0.0, 0.0, 0.0, 2.0, 2.0,
    2.0, 0.0, 1.0, 0.0, 2.0, 2.0, 0.0, 2.0
  };
  constant Real ml_m[16] = {
    0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0,
    0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0
  };
  constant Real ml_me[16] = {
    0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0,
    0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0
  };
  constant Real ml_mp[16] = {
    1.0, -1.0, 0.0, 2.0, 0.0, 0.0, -1.0, -2.0,
    1.0, -1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0
  };
  constant Real ml_f[16] = {
    0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 2.0, 0.0, -2.0, 2.0, 0.0
  };
  // Longitude coefficients [1e-6 deg]
  constant Real ml_sl[16] = {
    6288774.0, 1274027.0, 658314.0, 213618.0, -185116.0, -114332.0, 58793.0, 57066.0,
     53322.0,   45758.0, -40923.0, -34720.0,  -30383.0,   15327.0, -12528.0, 10980.0
  };
  // Distance coefficients [1e-3 km = m]
  constant Real ml_sr[16] = {
    -20905355.0, -3699111.0, -2955968.0, -569925.0, 48888.0, -3149.0, 246158.0, -152138.0,
      -170733.0,  -204586.0,  -129620.0,  108743.0, 104755.0,  10321.0,      0.0,   79661.0
  };

  constant Real mb_d[10] = {0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0, 0.0, 2.0, 0.0};
  constant Real mb_m[10] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  constant Real mb_mp[10] = {0.0, 1.0, 1.0, 0.0, -1.0, -1.0, 0.0, 2.0, 1.0, -2.0};
  constant Real mb_f[10] = {1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0};
  // Latitude coefficients [1e-6 deg]
  constant Real ml_sb[10] = {
    5128122.0, 280602.0, 277693.0, 173237.0, 55413.0,
     46271.0,   32573.0,  17198.0,   9266.0,   8822.0
  };

  function sunPosMOD "Low-precision solar position in mean equator & equinox of date [m]"
    input Real jd_tt;
    output Real r_sun_mod[3];
  protected
    Real T;
    Real L0; Real M;
    Real e;
    Real C_eq;
    Real lam;
    Real nu;
    Real R_m;
    Real eps;
    Real cl; Real sl;
  algorithm
    T := (jd_tt - 2451545.0) / 36525.0;
    L0 := (280.46646 + (36000.76983 + 0.0003032 * T) * T) * Constants.deg2rad;
    M := (357.52911 + (35999.05029 - 0.0001537 * T) * T) * Constants.deg2rad;
    e := 0.016708634 + (-0.000042037 - 0.0000001267 * T) * T;
    C_eq := ((1.914602 - (0.004817 + 0.000014 * T) * T) * sin(M)
      + (0.019993 - 0.000101 * T) * sin(2.0 * M)
      + 0.000289 * sin(3.0 * M)) * Constants.deg2rad;
    lam := L0 + C_eq;
    nu := M + C_eq;
    R_m := au_m * (1.000001018 * (1.0 - e * e)) / (1.0 + e * cos(nu));
    eps := EO.meanObliquityRad(T);
    cl := cos(lam);
    sl := sin(lam);
    r_sun_mod := {R_m * cl, R_m * cos(eps) * sl, R_m * sin(eps) * sl};
  end sunPosMOD;

  function sunPosJ2000 "Solar position vector in J2000 ECI [m]"
    input Real jd_tt;
    output Real r_sun[3];
  protected
    Real T;
    Real P[3, 3];
  algorithm
    T := (jd_tt - 2451545.0) / 36525.0;
    P := EO.precessionMatrix(T);
    r_sun := transpose(P) * sunPosMOD(jd_tt);
  end sunPosJ2000;

  function sunRaDecTOD "Solar true-of-date right ascension and declination {ra_rad, dec_rad}"
    input Real jd_tt;
    output Real radec[2];
  protected
    Real r_tod[3];
  algorithm
    r_tod := EO.nutationPrecessionMatrix(jd_tt) * sunPosJ2000(jd_tt);
    radec := {
      atan2(r_tod[2], r_tod[1]),
      atan2(r_tod[3], sqrt(r_tod[1] * r_tod[1] + r_tod[2] * r_tod[2]))
    };
  end sunRaDecTOD;

  function moonPosJ2000 "Lunar position vector in J2000 ECI [m] (truncated ELP-2000 / Meeus Ch. 47)"
    input Real jd_tt;
    output Real r_moon[3];
  protected
    Real T;
    Real Lp; Real D; Real M; Real Mp; Real F;
    Real E; Real e_fac;
    Real sum_l; Real sum_r; Real sum_b;
    Real arg;
    Real lam; Real bet; Real dist_m;
    Real eps;
    Real x_ecl; Real y_ecl; Real z_ecl;
    Real r_mod[3];
    Real P[3, 3];
  algorithm
    T := (jd_tt - 2451545.0) / 36525.0;
    Lp := (218.3164477 + (481267.88123421 + (-0.0015786 + T / 538841.0) * T) * T) * Constants.deg2rad;
    D := (297.8501921 + (445267.1114034 + (-0.0018819 + T / 545868.0) * T) * T) * Constants.deg2rad;
    M := (357.5291092 + (35999.0502909 - 0.0001536 * T) * T) * Constants.deg2rad;
    Mp := (134.9633964 + (477198.8675055 + (0.0087414 + T / 69699.0) * T) * T) * Constants.deg2rad;
    F := (93.2720950 + (483202.0175233 + (-0.0036539 - T / 3526000.0) * T) * T) * Constants.deg2rad;
    E := 1.0 - 0.002516 * T - 0.0000074 * T * T;
    sum_l := 0.0;
    sum_r := 0.0;
    for i in 1:16 loop
      arg := ml_d[i] * D + ml_m[i] * M + ml_mp[i] * Mp + ml_f[i] * F;
      e_fac := 1.0 + ml_me[i] * (E - 1.0);
      sum_l := sum_l + ml_sl[i] * e_fac * sin(arg);
      sum_r := sum_r + ml_sr[i] * e_fac * cos(arg);
    end for;
    sum_b := 0.0;
    for i in 1:10 loop
      arg := mb_d[i] * D + mb_m[i] * M + mb_mp[i] * Mp + mb_f[i] * F;
      sum_b := sum_b + ml_sb[i] * sin(arg);
    end for;
    lam := Lp + sum_l * 1.0e-6 * Constants.deg2rad;
    bet := sum_b * 1.0e-6 * Constants.deg2rad;
    dist_m := 385000560.0 + sum_r;
    x_ecl := dist_m * cos(bet) * cos(lam);
    y_ecl := dist_m * cos(bet) * sin(lam);
    z_ecl := dist_m * sin(bet);
    eps := EO.meanObliquityRad(T);
    r_mod := {x_ecl, y_ecl * cos(eps) - z_ecl * sin(eps), y_ecl * sin(eps) + z_ecl * cos(eps)};
    P := EO.precessionMatrix(T);
    r_moon := transpose(P) * r_mod;
  end moonPosJ2000;

  function thirdBodyAccel "Point-mass third-body gravitational perturbation [m/s^2]"
    input Real r_sc[3];
    input Real r_body[3];
    input Real mu_body;
    output Real a_3b[3];
  protected
    Real d[3];
    Real d2; Real rb2;
    Real inv_d3; Real inv_rb3;
  algorithm
    d := {r_body[1] - r_sc[1], r_body[2] - r_sc[2], r_body[3] - r_sc[3]};
    d2 := d[1] * d[1] + d[2] * d[2] + d[3] * d[3];
    rb2 := r_body[1] * r_body[1] + r_body[2] * r_body[2] + r_body[3] * r_body[3];
    inv_d3 := 1.0 / (d2 * sqrt(d2));
    inv_rb3 := 1.0 / (rb2 * sqrt(rb2));
    a_3b := {
      mu_body * (d[1] * inv_d3 - r_body[1] * inv_rb3),
      mu_body * (d[2] * inv_d3 - r_body[2] * inv_rb3),
      mu_body * (d[3] * inv_d3 - r_body[3] * inv_rb3)
    };
  end thirdBodyAccel;

  function sunMoonAccelECI "Combined Sun + Moon third-body perturbation in J2000 ECI [m/s^2]"
    input Real r_eci[3];
    input Real jd_tt;
    output Real a_3b[3];
  protected
    Real a_sun[3];
    Real a_moon[3];
  algorithm
    a_sun := thirdBodyAccel(r_eci, sunPosJ2000(jd_tt), Constants.mu_sun);
    a_moon := thirdBodyAccel(r_eci, moonPosJ2000(jd_tt), Constants.mu_moon);
    a_3b := {a_sun[1] + a_moon[1], a_sun[2] + a_moon[2], a_sun[3] + a_moon[3]};
  end sunMoonAccelECI;
end ThirdBodyEphemeris;
