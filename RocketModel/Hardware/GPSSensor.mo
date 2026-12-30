within RocketModel.Hardware;
model GPSSensor "Toggleable space-grade GNSS receiver truth model with lever-arm kinematics and Gauss-Markov position bias"
  import VehicleNESC = RocketModel.Generated.VehicleNESC;

  // Toggle & mounting/error parameters (defaults = Javad TR-2S LEO launch-vehicle GNSS receiver)
  // NOTE: Blend with `enabled` arithmetically so Rumoca 0.11.1 keeps runtime p[] slot.
  parameter Real enabled = 1.0 "1 = lever-arm + bias/noise enabled, 0 = ideal CM-origin noiseless GPS";
  parameter Real pos_vrs_m[3] = VehicleNESC.gps_pos_vrs_m "GPS antenna position in VRS {x_aft, y_right, z_down} [m]";
  parameter Real pos_bias_tau_s = VehicleNESC.gps_pos_bias_tau_s "Position bias Gauss-Markov correlation time [s]";
  parameter Real b_pos_start[3] = {0.0, 0.0, 0.0} "Initial correlated position bias in ECI [m]";

  // Driven by parent plant (not declared `input` for Rumoca component flattening)
  Real r_cm_eci[3] "Vehicle CM ECI position [m]";
  Real v_cm_eci[3] "Vehicle CM ECI velocity [m/s]";
  Real C_ib[3, 3] "Body-to-ECI direction cosine matrix";
  Real omega_b[3] "Body angular rate wrt ECI [rad/s]";
  Real x_cm "Longitudinal CM station aft of nose [m] (VRS +X aft)";
  Real n_pos_eci[3] "Additive white position noise in ECI [m]";
  Real n_vel_eci[3] "Additive white velocity noise in ECI [m/s]";
  Real w_bp_eci[3] "Position bias Gauss-Markov driving rate [m/s]";

  // Continuous Gauss-Markov position bias state (ECI frame)
  Real b_pos[3](start = b_pos_start, each fixed = true) "Time-correlated GPS position bias in ECI [m]";

  // Outputs
  Real r_gps_b[3] "CM-to-antenna lever arm in body frame [m]";
  Real r_true_eci[3] "Exact GPS antenna ECI position [m]";
  Real v_true_eci[3] "Exact GPS antenna ECI velocity [m/s]";
  Real r_meas_eci[3] "Measured GPS antenna ECI position [m]";
  Real v_meas_eci[3] "Measured GPS antenna ECI velocity [m/s]";

protected
  Real wxr[3];
  Real inv_tau_p;

equation
  inv_tau_p = 1.0 / pos_bias_tau_s;
  der(b_pos[1]) = enabled * (-inv_tau_p * b_pos[1] + w_bp_eci[1]);
  der(b_pos[2]) = enabled * (-inv_tau_p * b_pos[2] + w_bp_eci[2]);
  der(b_pos[3]) = enabled * (-inv_tau_p * b_pos[3] + w_bp_eci[3]);

  r_gps_b[1] = enabled * (x_cm - pos_vrs_m[1]);
  r_gps_b[2] = enabled * pos_vrs_m[2];
  r_gps_b[3] = enabled * pos_vrs_m[3];
  wxr[1] = omega_b[2] * r_gps_b[3] - omega_b[3] * r_gps_b[2];
  wxr[2] = omega_b[3] * r_gps_b[1] - omega_b[1] * r_gps_b[3];
  wxr[3] = omega_b[1] * r_gps_b[2] - omega_b[2] * r_gps_b[1];

  r_true_eci[1] = r_cm_eci[1] + C_ib[1, 1] * r_gps_b[1] + C_ib[1, 2] * r_gps_b[2] + C_ib[1, 3] * r_gps_b[3];
  r_true_eci[2] = r_cm_eci[2] + C_ib[2, 1] * r_gps_b[1] + C_ib[2, 2] * r_gps_b[2] + C_ib[2, 3] * r_gps_b[3];
  r_true_eci[3] = r_cm_eci[3] + C_ib[3, 1] * r_gps_b[1] + C_ib[3, 2] * r_gps_b[2] + C_ib[3, 3] * r_gps_b[3];
  v_true_eci[1] = v_cm_eci[1] + C_ib[1, 1] * wxr[1] + C_ib[1, 2] * wxr[2] + C_ib[1, 3] * wxr[3];
  v_true_eci[2] = v_cm_eci[2] + C_ib[2, 1] * wxr[1] + C_ib[2, 2] * wxr[2] + C_ib[2, 3] * wxr[3];
  v_true_eci[3] = v_cm_eci[3] + C_ib[3, 1] * wxr[1] + C_ib[3, 2] * wxr[2] + C_ib[3, 3] * wxr[3];

  r_meas_eci[1] = enabled * (r_true_eci[1] + b_pos[1] + n_pos_eci[1]) + (1.0 - enabled) * r_cm_eci[1];
  r_meas_eci[2] = enabled * (r_true_eci[2] + b_pos[2] + n_pos_eci[2]) + (1.0 - enabled) * r_cm_eci[2];
  r_meas_eci[3] = enabled * (r_true_eci[3] + b_pos[3] + n_pos_eci[3]) + (1.0 - enabled) * r_cm_eci[3];
  v_meas_eci[1] = enabled * (v_true_eci[1] + n_vel_eci[1]) + (1.0 - enabled) * v_cm_eci[1];
  v_meas_eci[2] = enabled * (v_true_eci[2] + n_vel_eci[2]) + (1.0 - enabled) * v_cm_eci[2];
  v_meas_eci[3] = enabled * (v_true_eci[3] + n_vel_eci[3]) + (1.0 - enabled) * v_cm_eci[3];
end GPSSensor;
