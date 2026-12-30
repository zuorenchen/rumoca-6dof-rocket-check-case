within RocketModel.Plant;
partial model CoreRigidBody6DOF "Shared 13-state rigid-body 6-DoF EOM with full symmetric 3x3 inertia tensor"
  import Constants = RocketModel.Constants;
  import Quat = RocketModel.Math.Quat;

  // Shared initial-condition and quaternion-stabilization parameters
  parameter Real r_start[3] = {Constants.re, 0.0, 0.0} "Initial ECI position [m]";
  parameter Real v_start[3] = {0.0, Constants.omega_e * Constants.re, 0.0} "Initial ECI velocity [m/s]";
  parameter Real q_start[4] = {1.0, 0.0, 0.0, 0.0} "Initial body-to-ECI quaternion [w, x, y, z]";
  parameter Real omega_start[3] = {0.0, 0.0, 0.0} "Initial body angular rate wrt ECI [rad/s]";
  parameter Real qnorm_gain = 1.0 "Baumgarte quaternion norm stabilization gain [1/s]";

  // Minimal 13 shared continuous states (slots 0..12)
  Real r_eci[3](start = r_start, each fixed = true) "ECI position [m]";
  Real v_eci[3](start = v_start, each fixed = true) "ECI velocity [m/s]";
  Real q_ib[4](start = q_start, each fixed = true) "Body-to-ECI quaternion [w, x, y, z]";
  Real omega_b[3](start = omega_start, each fixed = true) "Body angular rate wrt ECI [rad/s]";

protected
  Real C_ib[3, 3];
  Real F_tot_eci[3];
  Real H_body[3];
  Real gyro[3];
  Real rhs_omega[3];

  // Extension hooks provided by subclasses
  Real mass_inst "Instantaneous vehicle mass [kg]";
  Real I_mat[3, 3] "Symmetric 3x3 inertia tensor in body frame [kg*m^2]";
  Real g_eci[3] "Total gravitational acceleration in ECI [m/s^2]";
  Real F_tot_b[3] "Total non-gravity force in body frame [N]";
  Real M_net_b[3] "Net body moment excluding gyroscopic term [N*m]";

equation
  C_ib = Quat.toDCM(q_ib);
  F_tot_eci = C_ib * F_tot_b;
  H_body = I_mat * omega_b;
  gyro = {
    omega_b[2] * H_body[3] - omega_b[3] * H_body[2],
    omega_b[3] * H_body[1] - omega_b[1] * H_body[3],
    omega_b[1] * H_body[2] - omega_b[2] * H_body[1]
  };
  rhs_omega = M_net_b - gyro;

  der(r_eci) = v_eci;
  der(v_eci) = F_tot_eci / mass_inst + g_eci;
  der(q_ib) = Quat.kinematics(q_ib, omega_b, qnorm_gain);
  der(omega_b) = Quat.solveSymmetric3x3(I_mat, rhs_omega);
end CoreRigidBody6DOF;
