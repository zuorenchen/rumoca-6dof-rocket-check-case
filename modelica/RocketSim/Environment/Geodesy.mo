within RocketSim.Environment;
package Geodesy "Rotating WGS-84 geodesy and frame transforms"
  import Constants = RocketSim.Constants;

  function eciToECEF "Rotate ECI vector to ECEF at time t [s]"
    input Real r_eci[3];
    input Real t;
    output Real r_ecef[3];
  protected
    Real th;
    Real c;
    Real s;
  algorithm
    th := Constants.omega_e * t;
    c := cos(th);
    s := sin(th);
    r_ecef := {
      c * r_eci[1] + s * r_eci[2],
     -s * r_eci[1] + c * r_eci[2],
      r_eci[3]
    };
  end eciToECEF;

  function ecefToLLA "Closed-form 2-pass Bowring ECEF [m] -> {lat_rad, lon_rad, alt_m}"
    input Real r_ecef[3];
    output Real lla[3];
  protected
    Real x; Real y; Real z;
    Real p;
    Real lon;
    Real beta1; Real sb1; Real cb1;
    Real lat1;
    Real beta2; Real sb2; Real cb2;
    Real lat;
    Real sp; Real cp;
    Real N;
    Real h;
  algorithm
    x := r_ecef[1];
    y := r_ecef[2];
    z := r_ecef[3];
    p := sqrt(x * x + y * y);
    lon := atan2(y, x);
    beta1 := atan2(Constants.re * z, Constants.rp * p);
    sb1 := sin(beta1);
    cb1 := cos(beta1);
    lat1 := atan2(
      z + Constants.ep2 * Constants.rp * sb1 * sb1 * sb1,
      p - Constants.e2 * Constants.re * cb1 * cb1 * cb1);
    beta2 := atan2((1.0 - Constants.f) * sin(lat1), cos(lat1));
    sb2 := sin(beta2);
    cb2 := cos(beta2);
    lat := atan2(
      z + Constants.ep2 * Constants.rp * sb2 * sb2 * sb2,
      p - Constants.e2 * Constants.re * cb2 * cb2 * cb2);
    sp := sin(lat);
    cp := cos(lat);
    N := Constants.re / sqrt(1.0 - Constants.e2 * sp * sp);
    h := p * cp + (z + Constants.e2 * N * sp) * sp - N;
    lla := {lat, lon, h};
  end ecefToLLA;

  function nedToECIDCM "Direction cosine matrix C_in (local NED -> ECI)"
    input Real lat_rad;
    input Real lon_inertial_rad;
    output Real C_in[3, 3];
  protected
    Real sp; Real cp;
    Real sl; Real cl;
  algorithm
    sp := sin(lat_rad);
    cp := cos(lat_rad);
    sl := sin(lon_inertial_rad);
    cl := cos(lon_inertial_rad);
    // Columns: North, East, Down expressed in ECI
    C_in := [
      -sp * cl, -sl, -cp * cl;
      -sp * sl,  cl, -cp * sl;
       cp,       0.0, -sp
    ];
  end nedToECIDCM;

  function airRelativeVelocityECI "Velocity relative to rigidly rotating still atmosphere in ECI [m/s]"
    input Real r_eci[3];
    input Real v_eci[3];
    output Real v_rel_eci[3];
  algorithm
    // v_rel = v_eci - (omega_e x r_eci), omega_e = {0, 0, omega_e}
    v_rel_eci := {
      v_eci[1] + Constants.omega_e * r_eci[2],
      v_eci[2] - Constants.omega_e * r_eci[1],
      v_eci[3]
    };
  end airRelativeVelocityECI;
end Geodesy;
