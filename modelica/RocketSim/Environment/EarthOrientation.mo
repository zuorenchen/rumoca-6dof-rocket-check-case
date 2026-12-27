within RocketSim.Environment;
package EarthOrientation "IAU-76 Precession, top-18 IAU-80 Nutation, IAU-82 GMST, and IAU-94 GAST (J2000 <-> ECEF)"
  import Constants = RocketSim.Constants;

  constant Real arcsec2rad = Constants.pi / (180.0 * 3600.0);

  // Top 18 IAU-1980 nutation terms (Delaunay multipliers: l, lp, F, D, Om)
  constant Real nut_kl[18] = {
    0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
    0.0, 1.0, 0.0, -1.0, 1.0, 0.0, -1.0, -1.0, 1.0
  };
  constant Real nut_klp[18] = {
    0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0,
    -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
  };
  constant Real nut_kF[18] = {
    0.0, 2.0, 2.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0,
    2.0, 0.0, 2.0, 2.0, 0.0, 0.0, 2.0, 0.0, 2.0
  };
  constant Real nut_kD[18] = {
    0.0, -2.0, 0.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0,
    -2.0, -2.0, -2.0, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0
  };
  constant Real nut_kOm[18] = {
    1.0, 2.0, 2.0, 2.0, 0.0, 0.0, 2.0, 1.0, 2.0,
    2.0, 0.0, 1.0, 2.0, 1.0, 0.0, 2.0, 1.0, 1.0
  };
  // Coefficients in units of 0.0001 arcsec: dpsi = (a0 + a1*T)*sin(arg), deps = (b0 + b1*T)*cos(arg)
  constant Real nut_a0[18] = {
    -171996.0, -13187.0, -2274.0, 2062.0, 1426.0, 712.0, -517.0, -386.0, -301.0,
     217.0, -158.0, 129.0, 123.0, 63.0, 63.0, -59.0, -58.0, -51.0
  };
  constant Real nut_a1[18] = {
    -174.2, -1.6, -0.2, 0.2, -3.4, 0.1, 1.2, -0.4, 0.0,
    -0.5, 0.0, 0.1, 0.0, 0.1, 0.0, 0.0, -0.1, 0.0
  };
  constant Real nut_b0[18] = {
    92025.0, 5736.0, 977.0, -895.0, 54.0, -7.0, 224.0, 200.0, 129.0,
    -95.0, 0.0, -70.0, -53.0, -33.0, 0.0, 26.0, 32.0, 27.0
  };
  constant Real nut_b1[18] = {
    8.9, -3.1, -0.5, 0.5, -0.1, 0.0, -0.6, 0.0, -0.1,
    0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
  };

  function rxMat "Frame rotation matrix Rx(a)"
    input Real a;
    output Real R[3, 3];
  protected
    Real c; Real s;
  algorithm
    c := cos(a);
    s := sin(a);
    R := [1.0, 0.0, 0.0; 0.0, c, s; 0.0, -s, c];
  end rxMat;

  function ryMat "Frame rotation matrix Ry(a)"
    input Real a;
    output Real R[3, 3];
  protected
    Real c; Real s;
  algorithm
    c := cos(a);
    s := sin(a);
    R := [c, 0.0, -s; 0.0, 1.0, 0.0; s, 0.0, c];
  end ryMat;

  function rzMat "Frame rotation matrix Rz(a)"
    input Real a;
    output Real R[3, 3];
  protected
    Real c; Real s;
  algorithm
    c := cos(a);
    s := sin(a);
    R := [c, s, 0.0; -s, c, 0.0; 0.0, 0.0, 1.0];
  end rzMat;

  function mat3Mul "Multiply two 3x3 matrices"
    input Real A[3, 3];
    input Real B[3, 3];
    output Real C[3, 3];
  algorithm
    C := [
      A[1, 1] * B[1, 1] + A[1, 2] * B[2, 1] + A[1, 3] * B[3, 1],
      A[1, 1] * B[1, 2] + A[1, 2] * B[2, 2] + A[1, 3] * B[3, 2],
      A[1, 1] * B[1, 3] + A[1, 2] * B[2, 3] + A[1, 3] * B[3, 3];
      A[2, 1] * B[1, 1] + A[2, 2] * B[2, 1] + A[2, 3] * B[3, 1],
      A[2, 1] * B[1, 2] + A[2, 2] * B[2, 2] + A[2, 3] * B[3, 2],
      A[2, 1] * B[1, 3] + A[2, 2] * B[2, 3] + A[2, 3] * B[3, 3];
      A[3, 1] * B[1, 1] + A[3, 2] * B[2, 1] + A[3, 3] * B[3, 1],
      A[3, 1] * B[1, 2] + A[3, 2] * B[2, 2] + A[3, 3] * B[3, 2],
      A[3, 1] * B[1, 3] + A[3, 2] * B[2, 3] + A[3, 3] * B[3, 3]
    ];
  end mat3Mul;

  function meanObliquityRad "IAU-1976 mean obliquity of the ecliptic [rad]"
    input Real T_tt;
    output Real eps_bar;
  algorithm
    eps_bar := (84381.448 + (-46.8150 + (-0.00059 + 0.001813 * T_tt) * T_tt) * T_tt) * arcsec2rad;
  end meanObliquityRad;

  function precessionMatrix "IAU-1976 precession matrix P (J2000 -> MOD)"
    input Real T_tt;
    output Real P[3, 3];
  protected
    Real zeta; Real z_p; Real theta;
  algorithm
    zeta := (2306.2181 + (0.30188 + 0.017998 * T_tt) * T_tt) * T_tt * arcsec2rad;
    z_p := (2306.2181 + (1.09468 + 0.018203 * T_tt) * T_tt) * T_tt * arcsec2rad;
    theta := (2004.3109 + (-0.42665 - 0.041833 * T_tt) * T_tt) * T_tt * arcsec2rad;
    P := mat3Mul(rzMat(-z_p), mat3Mul(ryMat(theta), rzMat(-zeta)));
  end precessionMatrix;

  function nutationAngles "Top-18 IAU-1980 nutation angles {dpsi, deps, eps_bar, Om} [rad]"
    input Real T_tt;
    output Real out[4];
  protected
    Real l; Real lp; Real F; Real D; Real Om;
    Real dpsi; Real deps;
    Real eps_bar;
    Real arg;
  algorithm
    l := (134.96298139 + (1717915.9228 + (31.310 + 0.064 * T_tt) * T_tt) * T_tt / 3600.0) * Constants.deg2rad;
    lp := (357.52772333 + (129596.5812 + (-0.577 - 0.012 * T_tt) * T_tt) * T_tt / 3600.0) * Constants.deg2rad;
    F := (93.27191028 + (1739527.2631 + (-13.257 + 0.011 * T_tt) * T_tt) * T_tt / 3600.0) * Constants.deg2rad;
    D := (297.85036306 + (1602961.6013 + (-6.891 + 0.019 * T_tt) * T_tt) * T_tt / 3600.0) * Constants.deg2rad;
    Om := (125.04452222 + (-6962.8905 + (7.455 + 0.008 * T_tt) * T_tt) * T_tt / 3600.0) * Constants.deg2rad;
    dpsi := 0.0;
    deps := 0.0;
    for i in 1:18 loop
      arg := nut_kl[i] * l + nut_klp[i] * lp + nut_kF[i] * F + nut_kD[i] * D + nut_kOm[i] * Om;
      dpsi := dpsi + (nut_a0[i] + nut_a1[i] * T_tt) * sin(arg);
      deps := deps + (nut_b0[i] + nut_b1[i] * T_tt) * cos(arg);
    end for;
    dpsi := dpsi * 1.0e-4 * arcsec2rad;
    deps := deps * 1.0e-4 * arcsec2rad;
    eps_bar := meanObliquityRad(T_tt);
    out := {dpsi, deps, eps_bar, Om};
  end nutationAngles;

  function nutationPrecessionMatrix "Combined IAU-76/80 matrix NP = N * P (J2000 -> TOD)"
    input Real jd_tt;
    output Real NP[3, 3];
  protected
    Real T_tt;
    Real P[3, 3];
    Real na[4];
    Real N[3, 3];
  algorithm
    T_tt := (jd_tt - 2451545.0) / 36525.0;
    P := precessionMatrix(T_tt);
    na := nutationAngles(T_tt);
    N := mat3Mul(rxMat(-(na[3] + na[2])), mat3Mul(rzMat(-na[1]), rxMat(na[3])));
    NP := mat3Mul(N, P);
  end nutationPrecessionMatrix;

  function gastRad "Greenwich Apparent Sidereal Time [rad] (IAU-1982 GMST + IAU-1994 eq. of equinoxes)"
    input Real jd_ut1;
    input Real jd_tt;
    output Real gast;
  protected
    Real T_ut1;
    Real T_tt;
    Real gmst_sec;
    Real gmst;
    Real na[4];
    Real eq_eq;
  algorithm
    T_ut1 := (jd_ut1 - 2451545.0) / 36525.0;
    T_tt := (jd_tt - 2451545.0) / 36525.0;
    gmst_sec := 67310.54841
      + (876600.0 * 3600.0 + 8640184.812866) * T_ut1
      + 0.093104 * T_ut1 * T_ut1
      - 6.2e-6 * T_ut1 * T_ut1 * T_ut1;
    gmst := gmst_sec * (2.0 * Constants.pi / 86400.0);
    na := nutationAngles(T_tt);
    eq_eq := na[1] * cos(na[3]) + (0.00264 * sin(na[4]) + 0.000063 * sin(2.0 * na[4])) * arcsec2rad;
    gast := gmst + eq_eq;
  end gastRad;

  function rnpMatrix "Full J2000 -> ECEF matrix M_rnp = Rz(GAST) * N * P"
    input Real jd_ut1;
    input Real jd_tt;
    output Real M_rnp[3, 3];
  algorithm
    M_rnp := mat3Mul(rzMat(gastRad(jd_ut1, jd_tt)), nutationPrecessionMatrix(jd_tt));
  end rnpMatrix;

  function truePoleECI "Earth true-of-date spin axis unit vector expressed in J2000 ECI"
    input Real jd_tt;
    output Real pole_eci[3];
  protected
    Real NP[3, 3];
  algorithm
    NP := nutationPrecessionMatrix(jd_tt);
    pole_eci := {NP[3, 1], NP[3, 2], NP[3, 3]};
  end truePoleECI;
end EarthOrientation;
