within RocketModel.Environment;
package GravityJ2 "J2 zonal harmonic gravitation in ECI frame (NASA Vol. II Eqs. 29-31)"
  import Constants = RocketModel.Constants;

  function accelECIModal "Gravitational acceleration in ECI [m/s^2] with selectable mu and J2 scale (0 = 1/r^2, 1 = J2)"
    input Real r_eci[3];
    input Real mu_val;
    input Real j2_scale;
    output Real g_eci[3];
  protected
    Real x; Real y; Real z;
    Real r2; Real r; Real r3;
    Real z2_r2;
    Real k;
    Real s_xy;
    Real s_z;
    Real pref;
  algorithm
    x := r_eci[1];
    y := r_eci[2];
    z := r_eci[3];
    r2 := x * x + y * y + z * z;
    r := sqrt(r2);
    r3 := r * r2;
    z2_r2 := (z * z) / r2;
    k := 1.5 * j2_scale * Constants.J2 * (Constants.re * Constants.re) / r2;
    s_xy := 1.0 - k * (5.0 * z2_r2 - 1.0);
    s_z := 1.0 - k * (5.0 * z2_r2 - 3.0);
    pref := -mu_val / r3;
    g_eci := {pref * x * s_xy, pref * y * s_xy, pref * z * s_z};
  end accelECIModal;

  function accelECI "J2 gravitational acceleration vector in ECI [m/s^2]"
    input Real r_eci[3];
    output Real g_eci[3];
  algorithm
    g_eci := accelECIModal(r_eci, Constants.mu, 1.0);
  end accelECI;
end GravityJ2;
