within RocketSim.Math;
package Quat "Scalar-first unit quaternion q = {w, x, y, z} mapping body to reference frame"
  import Constants = RocketSim.Constants;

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

  function dcmToEuler321Deg "Extract 3-2-1 Euler angles {roll, pitch, yaw} [deg] from C_nb (body -> NED)"
    input Real C_nb[3, 3];
    output Real rpy_deg[3];
  protected
    Real sp;
    Real sp_c;
  algorithm
    sp := -C_nb[3, 1];
    sp_c := if sp > 1.0 then 1.0 elseif sp < -1.0 then -1.0 else sp;
    rpy_deg := {
      atan2(C_nb[3, 2], C_nb[3, 3]) * Constants.rad2deg,
      asin(sp_c) * Constants.rad2deg,
      atan2(C_nb[2, 1], C_nb[1, 1]) * Constants.rad2deg
    };
  end dcmToEuler321Deg;
end Quat;
