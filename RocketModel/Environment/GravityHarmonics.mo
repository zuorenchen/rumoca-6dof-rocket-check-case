within RocketModel.Environment;
package GravityHarmonics "GEM-T1 4x4/8x8 spherical harmonic gravitation (Cunningham) and gravity-gradient torque"
  import Constants = RocketModel.Constants;

  // Unnormalized GEM-T1 coefficients computed from NASA Vol. II Table 74 (rows n=0..8, cols m=0..8)
  constant Real C_un[9, 9] = [
    1.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00;
    0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00;
    -1.082625829965506e-03, 0.000000000000000e+00, 1.574321254433161e-06, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00;
    2.532612397082704e-06, 2.192406171024651e-06, 3.086207714109035e-07, 1.005367807699856e-07, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00;
    1.616196570000000e-06, -5.060534943395169e-07, 7.759202392138202e-08, 5.922225686490589e-08, -4.015217994162067e-09, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00;
    2.281179870572356e-07, -5.048202950229392e-08, 1.061296306628483e-07, -1.480612452499642e-08, -2.295578156758361e-09, 4.376780601836055e-10, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00;
    -5.339835140057015e-07, -6.402558157100545e-08, 6.420403769882974e-09, 1.284897988530587e-09, -3.512823153625943e-10, -2.144897543222304e-10, 2.110636094745111e-12, 0.000000000000000e+00, 0.000000000000000e+00;
    3.506355317354552e-07, 2.028143393548724e-07, 3.164475214185263e-08, 3.531940338773740e-09, -5.812960267870827e-10, 1.229870126296121e-12, -2.483846303840391e-11, 2.963640974256888e-14, 0.000000000000000e+00;
    1.892601179440077e-07, 1.982942436853502e-08, 5.780613188905761e-09, -2.018607999132237e-10, -3.211622302507612e-10, -4.512917071064088e-12, -1.854960928524297e-12, 3.591000404936784e-13, -1.515473667887735e-13
  ];

  constant Real S_un[9, 9] = [
    0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00;
    0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00;
    0.000000000000000e+00, 0.000000000000000e+00, -9.035926409099977e-07, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00;
    0.000000000000000e+00, 2.695930127908419e-07, -2.119137116588505e-07, 1.970570579501906e-07, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00;
    0.000000000000000e+00, -4.507373745049652e-07, 1.484817158247736e-07, -1.198942722476470e-08, 6.517397527353588e-09, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00;
    0.000000000000000e+00, -8.181853357373909e-08, -5.233825269741437e-08, -7.106893907073930e-09, 4.080689191767706e-10, -1.639918945269067e-09, 0.000000000000000e+00, 0.000000000000000e+00, 0.000000000000000e+00;
    0.000000000000000e+00, 1.879659082188462e-08, -4.665070433107450e-08, 9.626709715492008e-11, -1.791690690111469e-09, -4.339972773501995e-10, -5.506113624785049e-11, 0.000000000000000e+00, 0.000000000000000e+00;
    0.000000000000000e+00, 7.159525323739537e-08, 9.124401797495319e-09, -2.946262807869209e-09, -2.591146764236201e-10, 6.955231668627991e-12, 1.047514637444068e-11, 4.081355445888941e-13, 0.000000000000000e+00;
    0.000000000000000e+00, 3.760428871140226e-08, 5.622035234664841e-09, -8.789320749602511e-10, 8.842103638611610e-11, 1.543922890852292e-11, 8.736990032508950e-12, 3.817283338616400e-13, 1.559443834562689e-13
  ];

  function accelInverseSquare "Two-body inverse-square gravitation in ECI [m/s^2]"
    input Real r_eci[3];
    input Real mu_val;
    output Real g_eci[3];
  protected
    Real r2; Real inv_r3;
  algorithm
    r2 := r_eci[1] * r_eci[1] + r_eci[2] * r_eci[2] + r_eci[3] * r_eci[3];
    inv_r3 := -mu_val / (r2 * sqrt(r2));
    g_eci := {inv_r3 * r_eci[1], inv_r3 * r_eci[2], inv_r3 * r_eci[3]};
  end accelInverseSquare;

  // accelECEF4x4 and accelECEF8x8 are intentionally separate fixed-extent specializations
  // (V[6,6]/W[6,6] vs V[10,10]/W[10,10] and constant loop bounds) for Rumoca 0.11.1 static codegen.
  function accelECEF4x4 "GEM-T1 4x4 gravitational acceleration in ECEF via Cunningham recursion [m/s^2]"
    input Real r_ecef[3];
    input Real mu_val;
    output Real g_ecef[3];
  protected
    Real x; Real y; Real z;
    Real r2; Real d_r; Real rho; Real xr; Real yr; Real zr;
    Real V[6, 6];
    Real W[6, 6];
    Real ax; Real ay; Real az;
    Real fac; Real nf; Real mf;
    Real cnm; Real snm;
    Real scale;
  algorithm
    x := r_ecef[1]; y := r_ecef[2]; z := r_ecef[3];
    r2 := x * x + y * y + z * z;
    d_r := Constants.re / r2;
    rho := Constants.re * d_r;
    xr := x * d_r;
    yr := y * d_r;
    zr := z * d_r;
    V := fill(0.0, 6, 6);
    W := fill(0.0, 6, 6);
    V[1, 1] := Constants.re / sqrt(r2);
    W[1, 1] := 0.0;
    // Zonal column m = 0 (index 1) for n = 1..5 (indices 2..6)
    V[2, 1] := zr * V[1, 1];
    for n in 2:5 loop
      nf := n;
      V[n + 1, 1] := ((2.0 * nf - 1.0) * zr * V[n, 1] - (nf - 1.0) * rho * V[n - 1, 1]) / nf;
    end for;
    // Sectorial diagonal m = 1..5 (indices 2..6)
    for m in 1:5 loop
      mf := m;
      V[m + 1, m + 1] := (2.0 * mf - 1.0) * (xr * V[m, m] - yr * W[m, m]);
      W[m + 1, m + 1] := (2.0 * mf - 1.0) * (xr * W[m, m] + yr * V[m, m]);
    end for;
    // First sub-diagonal n = m + 1 for m = 1..4
    for m in 1:4 loop
      mf := m;
      V[m + 2, m + 1] := (2.0 * mf + 1.0) * zr * V[m + 1, m + 1];
      W[m + 2, m + 1] := (2.0 * mf + 1.0) * zr * W[m + 1, m + 1];
    end for;
    // Remaining tesseral terms n = m + 2..5 for m = 1..3
    for m in 1:3 loop
      mf := m;
      for n in (m + 2):5 loop
        nf := n;
        V[n + 1, m + 1] := ((2.0 * nf - 1.0) * zr * V[n, m + 1] - (nf + mf - 1.0) * rho * V[n - 1, m + 1]) / (nf - mf);
        W[n + 1, m + 1] := ((2.0 * nf - 1.0) * zr * W[n, m + 1] - (nf + mf - 1.0) * rho * W[n - 1, m + 1]) / (nf - mf);
      end for;
    end for;
    // Sum acceleration (Montenbruck & Gill Eq. 3.33) for degree n = 0..4
    ax := 0.0; ay := 0.0; az := 0.0;
    for n in 0:4 loop
      nf := n;
      cnm := C_un[n + 1, 1];
      ax := ax - cnm * V[n + 2, 2];
      ay := ay - cnm * W[n + 2, 2];
      az := az - (nf + 1.0) * cnm * V[n + 2, 1];
      for m in 1:n loop
        mf := m;
        cnm := C_un[n + 1, m + 1];
        snm := S_un[n + 1, m + 1];
        fac := (nf - mf + 2.0) * (nf - mf + 1.0);
        ax := ax + 0.5 * (-cnm * V[n + 2, m + 2] - snm * W[n + 2, m + 2]
          + fac * (cnm * V[n + 2, m] + snm * W[n + 2, m]));
        ay := ay + 0.5 * (-cnm * W[n + 2, m + 2] + snm * V[n + 2, m + 2]
          + fac * (-cnm * W[n + 2, m] + snm * V[n + 2, m]));
        az := az + (nf - mf + 1.0) * (-cnm * V[n + 2, m + 1] - snm * W[n + 2, m + 1]);
      end for;
    end for;
    scale := mu_val / (Constants.re * Constants.re);
    g_ecef := {scale * ax, scale * ay, scale * az};
  end accelECEF4x4;

  function cunningham8x8 "8x8 spherical harmonic gravitation in body-fixed frame via Cunningham recursion [m/s^2]"
    input Real r_bf[3];
    input Real R_ref;
    input Real mu_val;
    input Real C_arr[9, 9];
    input Real S_arr[9, 9];
    output Real g_bf[3];
  protected
    Real x; Real y; Real z;
    Real r2; Real d_r; Real rho; Real xr; Real yr; Real zr;
    Real V[10, 10];
    Real W[10, 10];
    Real ax; Real ay; Real az;
    Real fac; Real nf; Real mf;
    Real cnm; Real snm;
    Real scale;
  algorithm
    x := r_bf[1]; y := r_bf[2]; z := r_bf[3];
    r2 := x * x + y * y + z * z;
    d_r := R_ref / r2;
    rho := R_ref * d_r;
    xr := x * d_r;
    yr := y * d_r;
    zr := z * d_r;
    V := fill(0.0, 10, 10);
    W := fill(0.0, 10, 10);
    V[1, 1] := R_ref / sqrt(r2);
    W[1, 1] := 0.0;
    V[2, 1] := zr * V[1, 1];
    for n in 2:9 loop
      nf := n;
      V[n + 1, 1] := ((2.0 * nf - 1.0) * zr * V[n, 1] - (nf - 1.0) * rho * V[n - 1, 1]) / nf;
    end for;
    for m in 1:9 loop
      mf := m;
      V[m + 1, m + 1] := (2.0 * mf - 1.0) * (xr * V[m, m] - yr * W[m, m]);
      W[m + 1, m + 1] := (2.0 * mf - 1.0) * (xr * W[m, m] + yr * V[m, m]);
    end for;
    for m in 1:8 loop
      mf := m;
      V[m + 2, m + 1] := (2.0 * mf + 1.0) * zr * V[m + 1, m + 1];
      W[m + 2, m + 1] := (2.0 * mf + 1.0) * zr * W[m + 1, m + 1];
    end for;
    for m in 1:7 loop
      mf := m;
      for n in (m + 2):9 loop
        nf := n;
        V[n + 1, m + 1] := ((2.0 * nf - 1.0) * zr * V[n, m + 1] - (nf + mf - 1.0) * rho * V[n - 1, m + 1]) / (nf - mf);
        W[n + 1, m + 1] := ((2.0 * nf - 1.0) * zr * W[n, m + 1] - (nf + mf - 1.0) * rho * W[n - 1, m + 1]) / (nf - mf);
      end for;
    end for;
    ax := 0.0; ay := 0.0; az := 0.0;
    for n in 0:8 loop
      nf := n;
      cnm := C_arr[n + 1, 1];
      ax := ax - cnm * V[n + 2, 2];
      ay := ay - cnm * W[n + 2, 2];
      az := az - (nf + 1.0) * cnm * V[n + 2, 1];
      for m in 1:n loop
        mf := m;
        cnm := C_arr[n + 1, m + 1];
        snm := S_arr[n + 1, m + 1];
        fac := (nf - mf + 2.0) * (nf - mf + 1.0);
        ax := ax + 0.5 * (-cnm * V[n + 2, m + 2] - snm * W[n + 2, m + 2]
          + fac * (cnm * V[n + 2, m] + snm * W[n + 2, m]));
        ay := ay + 0.5 * (-cnm * W[n + 2, m + 2] + snm * V[n + 2, m + 2]
          + fac * (-cnm * W[n + 2, m] + snm * V[n + 2, m]));
        az := az + (nf - mf + 1.0) * (-cnm * V[n + 2, m + 1] - snm * W[n + 2, m + 1]);
      end for;
    end for;
    scale := mu_val / (R_ref * R_ref);
    g_bf := {scale * ax, scale * ay, scale * az};
  end cunningham8x8;

  function accelECEF8x8 "GEM-T1 8x8 gravitational acceleration in ECEF via Cunningham recursion [m/s^2]"
    input Real r_ecef[3];
    input Real mu_val;
    output Real g_ecef[3];
  algorithm
    g_ecef := cunningham8x8(r_ecef, Constants.re, mu_val, C_un, S_un);
  end accelECEF8x8;

  function accelHarmonicsECI "Select 4x4 or 8x8 harmonics rotated from ECEF to J2000 ECI"
    input Real r_eci[3];
    input Real M_rnp[3, 3];
    input Real mu_val;
    input Real grav_order;
    output Real g_eci[3];
  protected
    Real r_ecef[3];
    Real g_ecef[3];
  algorithm
    r_ecef := M_rnp * r_eci;
    g_ecef := if grav_order >= 6.0 then accelECEF8x8(r_ecef, mu_val) else accelECEF4x4(r_ecef, mu_val);
    g_eci := transpose(M_rnp) * g_ecef;
  end accelHarmonicsECI;

  function accelECISelect "Select inverse-square (<2), 4x4 (2..5), or 8x8 (>=6) gravitation in J2000 ECI"
    input Real r_eci[3];
    input Real M_rnp[3, 3];
    input Real mu_val;
    input Real grav_order;
    output Real g_eci[3];
  algorithm
    g_eci := if grav_order < 2.0 then accelInverseSquare(r_eci, mu_val) else accelHarmonicsECI(r_eci, M_rnp, mu_val, grav_order);
  end accelECISelect;

  function gravityGradientTorqueBody "Spherical central-body gravity-gradient torque (3*mu/r^5)*(r_b x I*r_b) [N*m]"
    input Real r_b[3];
    input Real I_mat[3, 3];
    input Real mu_val;
    output Real tau_b[3];
  protected
    Real r2;
    Real r5;
    Real Ir[3];
    Real c;
  algorithm
    r2 := r_b[1] * r_b[1] + r_b[2] * r_b[2] + r_b[3] * r_b[3];
    r5 := r2 * r2 * sqrt(r2);
    Ir := {
      I_mat[1, 1] * r_b[1] + I_mat[1, 2] * r_b[2] + I_mat[1, 3] * r_b[3],
      I_mat[2, 1] * r_b[1] + I_mat[2, 2] * r_b[2] + I_mat[2, 3] * r_b[3],
      I_mat[3, 1] * r_b[1] + I_mat[3, 2] * r_b[2] + I_mat[3, 3] * r_b[3]
    };
    c := 3.0 * mu_val / r5;
    tau_b := {
      c * (r_b[2] * Ir[3] - r_b[3] * Ir[2]),
      c * (r_b[3] * Ir[1] - r_b[1] * Ir[3]),
      c * (r_b[1] * Ir[2] - r_b[2] * Ir[1])
    };
  end gravityGradientTorqueBody;
end GravityHarmonics;
