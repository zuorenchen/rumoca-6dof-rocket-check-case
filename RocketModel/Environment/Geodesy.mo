within RocketModel.Environment;
package Geodesy "Rotating WGS-84 geodesy and frame transforms"
  import Constants = RocketModel.Constants;

  function eciToECEFRate "Rotate ECI vector to ECEF at time t [s] with given spin rate [rad/s]"
    input Real r_eci[3];
    input Real t;
    input Real omega_val;
    output Real r_ecef[3];
  protected
    Real th;
    Real c;
    Real s;
  algorithm
    th := omega_val * t;
    c := cos(th);
    s := sin(th);
    r_ecef := {
      c * r_eci[1] + s * r_eci[2],
     -s * r_eci[1] + c * r_eci[2],
      r_eci[3]
    };
  end eciToECEFRate;

  function eciToECEF "Rotate ECI vector to ECEF at time t [s]"
    input Real r_eci[3];
    input Real t;
    output Real r_ecef[3];
  algorithm
    r_ecef := eciToECEFRate(r_eci, t, Constants.omega_e);
  end eciToECEF;

  function ecefToLLAEllipsoid "Closed-form 2-pass Bowring ECEF [m] -> {lat_rad, lon_rad, alt_m} for given 1/f"
    input Real r_ecef[3];
    input Real inv_f_val;
    output Real lla[3];
  protected
    Real x; Real y; Real z;
    Real p;
    Real lon;
    Real f_val; Real rp_val; Real e2_val; Real ep2_val;
    Real beta1; Real sb1; Real cb1;
    Real lat1;
    Real beta2; Real sb2; Real cb2;
    Real lat;
    Real sp; Real cp;
    Real N;
    Real h;
  algorithm
    f_val := 1.0 / inv_f_val;
    rp_val := Constants.re * (1.0 - f_val);
    e2_val := f_val * (2.0 - f_val);
    ep2_val := (Constants.re * Constants.re - rp_val * rp_val) / (rp_val * rp_val);
    x := r_ecef[1];
    y := r_ecef[2];
    z := r_ecef[3];
    p := sqrt(x * x + y * y);
    lon := atan2(y, x);
    beta1 := atan2(Constants.re * z, rp_val * p);
    sb1 := sin(beta1);
    cb1 := cos(beta1);
    lat1 := atan2(
      z + ep2_val * rp_val * sb1 * sb1 * sb1,
      p - e2_val * Constants.re * cb1 * cb1 * cb1);
    beta2 := atan2((1.0 - f_val) * sin(lat1), cos(lat1));
    sb2 := sin(beta2);
    cb2 := cos(beta2);
    lat := atan2(
      z + ep2_val * rp_val * sb2 * sb2 * sb2,
      p - e2_val * Constants.re * cb2 * cb2 * cb2);
    sp := sin(lat);
    cp := cos(lat);
    N := Constants.re / sqrt(1.0 - e2_val * sp * sp);
    h := p * cp + (z + e2_val * N * sp) * sp - N;
    lla := {lat, lon, h};
  end ecefToLLAEllipsoid;

  function ecefToLLA "Closed-form 2-pass Bowring WGS-84 ECEF [m] -> {lat_rad, lon_rad, alt_m}"
    input Real r_ecef[3];
    output Real lla[3];
  algorithm
    lla := ecefToLLAEllipsoid(r_ecef, Constants.inv_f);
  end ecefToLLA;

  function ecefToLLASphere "Spherical Earth ECEF [m] -> {lat_rad, lon_rad, alt_m} using equal-area radius"
    input Real r_ecef[3];
    output Real lla[3];
  protected
    Real x; Real y; Real z;
    Real p;
    Real r;
  algorithm
    x := r_ecef[1];
    y := r_ecef[2];
    z := r_ecef[3];
    p := sqrt(x * x + y * y);
    r := sqrt(p * p + z * z);
    lla := {atan2(z, p), atan2(y, x), r - Constants.r_sphere};
  end ecefToLLASphere;

  function ecefToLLASelect "Select spherical (use_spherical > 0.5) or WGS-84 ECEF -> LLA"
    input Real r_ecef[3];
    input Real use_spherical;
    output Real lla[3];
  algorithm
    lla := if use_spherical > 0.5 then ecefToLLASphere(r_ecef) else ecefToLLA(r_ecef);
  end ecefToLLASelect;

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

  function airRelativeVelocityECIRate "Velocity relative to rotating atmosphere in ECI [m/s] with given spin rate"
    input Real r_eci[3];
    input Real v_eci[3];
    input Real omega_val;
    output Real v_rel_eci[3];
  algorithm
    // v_rel = v_eci - (omega_val x r_eci), omega = {0, 0, omega_val}
    v_rel_eci := {
      v_eci[1] + omega_val * r_eci[2],
      v_eci[2] - omega_val * r_eci[1],
      v_eci[3]
    };
  end airRelativeVelocityECIRate;

  function airRelativeVelocityECI "Velocity relative to rigidly rotating still atmosphere in ECI [m/s]"
    input Real r_eci[3];
    input Real v_eci[3];
    output Real v_rel_eci[3];
  algorithm
    v_rel_eci := airRelativeVelocityECIRate(r_eci, v_eci, Constants.omega_e);
  end airRelativeVelocityECI;
end Geodesy;
