within RocketModel.Math;
package Quat "Scalar-first unit quaternion q = {w, x, y, z} mapping body to reference frame"
  import Constants = RocketModel.Constants;

  function toDCM "Convert quaternion q_ib to direction cosine matrix C_ib (body -> inertial)"
    input Real q[4];
    output Real C[3, 3];
  protected
    Real w; Real x; Real y; Real z;
  algorithm
    w := q[1]; x := q[2]; y := q[3]; z := q[4];
    C := [
      1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y);
      2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x);
      2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y)
    ];
  end toDCM;

  function rotate "Rotate vector v from body frame to reference frame: C_ib * v"
    input Real q[4];
    input Real v[3];
    output Real out[3];
  protected
    Real C[3, 3];
  algorithm
    C := toDCM(q);
    out := {
      C[1, 1] * v[1] + C[1, 2] * v[2] + C[1, 3] * v[3],
      C[2, 1] * v[1] + C[2, 2] * v[2] + C[2, 3] * v[3],
      C[3, 1] * v[1] + C[3, 2] * v[2] + C[3, 3] * v[3]
    };
  end rotate;

  function rotateInv "Rotate vector v from reference frame to body frame: C_ib^T * v"
    input Real q[4];
    input Real v[3];
    output Real out[3];
  protected
    Real C[3, 3];
  algorithm
    C := toDCM(q);
    out := {
      C[1, 1] * v[1] + C[2, 1] * v[2] + C[3, 1] * v[3],
      C[1, 2] * v[1] + C[2, 2] * v[2] + C[3, 2] * v[3],
      C[1, 3] * v[1] + C[2, 3] * v[2] + C[3, 3] * v[3]
    };
  end rotateInv;

  function kinematics "Quaternion rate with Baumgarte unit-norm stabilization"
    input Real q[4];
    input Real w_b[3];
    input Real k_norm;
    output Real qdot[4];
  protected
    Real w; Real x; Real y; Real z;
    Real p; Real qr; Real r;
    Real nerr;
  algorithm
    w := q[1]; x := q[2]; y := q[3]; z := q[4];
    p := w_b[1]; qr := w_b[2]; r := w_b[3];
    nerr := k_norm * (w * w + x * x + y * y + z * z - 1.0);
    qdot := {
      0.5 * (-x * p - y * qr - z * r) - nerr * w,
      0.5 * ( w * p + y * r  - z * qr) - nerr * x,
      0.5 * ( w * qr + z * p - x * r) - nerr * y,
      0.5 * ( w * r + x * qr - y * p) - nerr * z
    };
  end kinematics;

  function dcmToEuler321Rad "Extract 3-2-1 Euler angles {roll, pitch, yaw} [rad] from C (body -> ref)"
    input Real C[3, 3];
    output Real rpy_rad[3];
  protected
    Real sp;
    Real sp_c;
  algorithm
    sp := -C[3, 1];
    sp_c := if sp > 1.0 then 1.0 elseif sp < -1.0 then -1.0 else sp;
    rpy_rad := {
      atan2(C[3, 2], C[3, 3]),
      asin(sp_c),
      atan2(C[2, 1], C[1, 1])
    };
  end dcmToEuler321Rad;

  function dcmToEuler321Deg "Extract 3-2-1 Euler angles {roll, pitch, yaw} [deg] from C_nb (body -> NED)"
    input Real C_nb[3, 3];
    output Real rpy_deg[3];
  protected
    Real rpy_rad[3];
  algorithm
    rpy_rad := dcmToEuler321Rad(C_nb);
    rpy_deg := {
      rpy_rad[1] * Constants.rad2deg,
      rpy_rad[2] * Constants.rad2deg,
      rpy_rad[3] * Constants.rad2deg
    };
  end dcmToEuler321Deg;

  function lvlhToECIDCM "Construct LVLH-to-ECI direction cosine matrix C_il (columns: x_l, y_l, z_l)"
    input Real r_eci[3];
    input Real v_eci[3];
    output Real C_il[3, 3];
  protected
    Real r_norm;
    Real h[3];
    Real h_norm;
    Real zl[3];
    Real yl[3];
    Real xl[3];
  algorithm
    r_norm := sqrt(r_eci[1] * r_eci[1] + r_eci[2] * r_eci[2] + r_eci[3] * r_eci[3]);
    zl := {-r_eci[1] / r_norm, -r_eci[2] / r_norm, -r_eci[3] / r_norm};
    h := {
      r_eci[2] * v_eci[3] - r_eci[3] * v_eci[2],
      r_eci[3] * v_eci[1] - r_eci[1] * v_eci[3],
      r_eci[1] * v_eci[2] - r_eci[2] * v_eci[1]
    };
    h_norm := sqrt(h[1] * h[1] + h[2] * h[2] + h[3] * h[3]);
    yl := {-h[1] / h_norm, -h[2] / h_norm, -h[3] / h_norm};
    xl := {
      yl[2] * zl[3] - yl[3] * zl[2],
      yl[3] * zl[1] - yl[1] * zl[3],
      yl[1] * zl[2] - yl[2] * zl[1]
    };
    C_il := [
      xl[1], yl[1], zl[1];
      xl[2], yl[2], zl[2];
      xl[3], yl[3], zl[3]
    ];
  end lvlhToECIDCM;

  function solveSymmetric3x3 "Closed-form Cramer solve A * x = b for symmetric 3x3 inertia matrix"
    input Real A[3, 3];
    input Real b[3];
    output Real x[3];
  protected
    Real a11; Real a12; Real a13;
    Real a22; Real a23; Real a33;
    Real c11; Real c12; Real c13;
    Real c22; Real c23; Real c33;
    Real det;
    Real inv_det;
  algorithm
    a11 := A[1, 1]; a12 := A[1, 2]; a13 := A[1, 3];
    a22 := A[2, 2]; a23 := A[2, 3]; a33 := A[3, 3];
    c11 := a22 * a33 - a23 * a23;
    c12 := a13 * a23 - a12 * a33;
    c13 := a12 * a23 - a13 * a22;
    c22 := a11 * a33 - a13 * a13;
    c23 := a12 * a13 - a11 * a23;
    c33 := a11 * a22 - a12 * a12;
    det := a11 * c11 + a12 * c12 + a13 * c13;
    inv_det := 1.0 / det;
    x := {
      (c11 * b[1] + c12 * b[2] + c13 * b[3]) * inv_det,
      (c12 * b[1] + c22 * b[2] + c23 * b[3]) * inv_det,
      (c13 * b[1] + c23 * b[2] + c33 * b[3]) * inv_det
    };
  end solveSymmetric3x3;
end Quat;
