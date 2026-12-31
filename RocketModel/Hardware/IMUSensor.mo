within RocketModel.Hardware;
model IMUSensor "Toggleable strapdown IMU truth model with lever-arm kinematics, Gauss-Markov biases, calibration matrix, and saturation"
  import Constants = RocketModel.Constants;
  import VehicleNESC = RocketModel.Generated.VehicleNESC;

  // Toggle & mounting/error parameters (defaults = Northrop Grumman LN-200S space-grade FOG IMU)
  // NOTE: Blend with `enabled` arithmetically so Rumoca 0.11.1 keeps runtime p[] slot.
  parameter Real enabled = 1.0 "1 = full lever-arm + error/bias/sat model, 0 = ideal CM-origin noiseless IMU";
  parameter Real pos_vrs_m[3] = VehicleNESC.imu_pos_vrs_m "IMU position in VRS {x_aft, y_right, z_down} [m]";
  parameter Real C_sb[3, 3] = [1.0, 0.0, 0.0; 0.0, 1.0, 0.0; 0.0, 0.0, 1.0] "Mounting DCM body -> sensor";
  parameter Real M_a[3, 3] = [1.0, 0.0, 0.0; 0.0, 1.0, 0.0; 0.0, 0.0, 1.0] "Accelerometer scale-factor/misalignment matrix";
  parameter Real M_g[3, 3] = [1.0, 0.0, 0.0; 0.0, 1.0, 0.0; 0.0, 0.0, 1.0] "Gyroscope scale-factor/misalignment matrix";
  parameter Real b_a_turnon[3] = {0.0, 0.0, 0.0} "Turn-on accelerometer bias in sensor frame [m/s^2]";
  parameter Real b_g_turnon[3] = {0.0, 0.0, 0.0} "Turn-on gyro bias in sensor frame [rad/s]";
  parameter Real accel_bias_tau_s = VehicleNESC.imu_accel_bias_tau_s "Accelerometer bias Gauss-Markov correlation time [s]";
  parameter Real gyro_bias_tau_s = VehicleNESC.imu_gyro_bias_tau_s "Gyro bias Gauss-Markov correlation time [s]";
  parameter Real accel_range_mps2 = VehicleNESC.imu_accel_range_g * Constants.g0_us76 "Accelerometer saturation limit [m/s^2]";
  parameter Real gyro_range_rad_s = VehicleNESC.imu_gyro_range_deg_s * Constants.deg2rad "Gyro saturation limit [rad/s]";
  parameter Real b_a_drift_start[3] = {0.0, 0.0, 0.0} "Initial drifting accel bias [m/s^2]";
  parameter Real b_g_drift_start[3] = {0.0, 0.0, 0.0} "Initial drifting gyro bias [rad/s]";

  // Driven by parent plant (not declared `input` for Rumoca component flattening)
  Real F_tot_b[3] "Total non-gravitational force on vehicle in body frame [N]";
  Real mass_kg "Instantaneous active vehicle mass [kg]";
  Real x_cm "Longitudinal CM station aft of nose [m] (VRS +X aft)";
  Real omega_b[3] "Body angular rate wrt ECI [rad/s]";
  Real omega_dot_b[3] "Body angular acceleration wrt ECI [rad/s^2]";
  Real domega_flex_b[3] "Local bending angular rate added in body frame [rad/s]";
  Real df_flex_b[3] "Local bending specific force added in body frame [m/s^2]";
  Real n_accel_s[3] "Additive accelerometer white noise in sensor frame [m/s^2]";
  Real n_gyro_s[3] "Additive gyro white noise in sensor frame [rad/s]";
  Real w_ba_s[3] "Accel bias Gauss-Markov driving rate [m/s^3]";
  Real w_bg_s[3] "Gyro bias Gauss-Markov driving rate [rad/s^2]";

  // Continuous Gauss-Markov bias drift states (sensor frame)
  Real b_g_drift[3](start = b_g_drift_start, each fixed = true) "Gyro bias drift [rad/s]";
  Real b_a_drift[3](start = b_a_drift_start, each fixed = true) "Accel bias drift [m/s^2]";

  // Outputs
  Real r_imu_b[3] "CM-to-IMU lever arm in body frame [m]";
  Real f_true_b[3] "Exact non-gravitational specific force at IMU mount in body frame [m/s^2]";
  Real f_meas_b[3] "Measured specific force in body frame [m/s^2]";
  Real omega_meas_b[3] "Measured angular rate in body frame [rad/s]";
  Real b_g_total[3] "Total gyro bias (turn-on + drift) in sensor frame [rad/s]";
  Real b_a_total[3] "Total accel bias (turn-on + drift) in sensor frame [m/s^2]";
  Real sat_accel "1.0 if any accelerometer axis saturated, else 0.0";
  Real sat_gyro "1.0 if any gyro axis saturated, else 0.0";

protected
  Real f_cm[3];
  Real wxr[3];
  Real wxwxr[3];
  Real alpha_xr[3];
  Real f_csb[3];
  Real w_csb[3];
  Real f_s_raw[3];
  Real w_s_raw[3];
  Real f_s_clip[3];
  Real w_s_clip[3];
  Real f_body_err[3];
  Real w_body_err[3];
  Real f_max_abs;
  Real w_max_abs;
  Real inv_tau_a;
  Real inv_tau_g;
  Real sat_a_raw;
  Real sat_g_raw;

equation
  // Gauss-Markov bias drift dynamics (scalarized; blended with runtime `enabled`)
  inv_tau_g = 1.0 / gyro_bias_tau_s;
  inv_tau_a = 1.0 / accel_bias_tau_s;
  der(b_g_drift[1]) = enabled * (-inv_tau_g * b_g_drift[1] + w_bg_s[1]);
  der(b_g_drift[2]) = enabled * (-inv_tau_g * b_g_drift[2] + w_bg_s[2]);
  der(b_g_drift[3]) = enabled * (-inv_tau_g * b_g_drift[3] + w_bg_s[3]);
  der(b_a_drift[1]) = enabled * (-inv_tau_a * b_a_drift[1] + w_ba_s[1]);
  der(b_a_drift[2]) = enabled * (-inv_tau_a * b_a_drift[2] + w_ba_s[2]);
  der(b_a_drift[3]) = enabled * (-inv_tau_a * b_a_drift[3] + w_ba_s[3]);
  b_g_total[1] = enabled * (b_g_turnon[1] + b_g_drift[1]);
  b_g_total[2] = enabled * (b_g_turnon[2] + b_g_drift[2]);
  b_g_total[3] = enabled * (b_g_turnon[3] + b_g_drift[3]);
  b_a_total[1] = enabled * (b_a_turnon[1] + b_a_drift[1]);
  b_a_total[2] = enabled * (b_a_turnon[2] + b_a_drift[2]);
  b_a_total[3] = enabled * (b_a_turnon[3] + b_a_drift[3]);

  // CM-to-IMU lever arm in aerospace body frame (+X fwd, +Y right, +Z down)
  r_imu_b[1] = enabled * (x_cm - pos_vrs_m[1]);
  r_imu_b[2] = enabled * pos_vrs_m[2];
  r_imu_b[3] = enabled * pos_vrs_m[3];

  // Exact non-gravitational specific force at IMU mount: f_cm + omega_dot x r + omega x (omega x r)
  f_cm[1] = F_tot_b[1] / mass_kg;
  f_cm[2] = F_tot_b[2] / mass_kg;
  f_cm[3] = F_tot_b[3] / mass_kg;
  alpha_xr[1] = omega_dot_b[2] * r_imu_b[3] - omega_dot_b[3] * r_imu_b[2];
  alpha_xr[2] = omega_dot_b[3] * r_imu_b[1] - omega_dot_b[1] * r_imu_b[3];
  alpha_xr[3] = omega_dot_b[1] * r_imu_b[2] - omega_dot_b[2] * r_imu_b[1];
  wxr[1] = omega_b[2] * r_imu_b[3] - omega_b[3] * r_imu_b[2];
  wxr[2] = omega_b[3] * r_imu_b[1] - omega_b[1] * r_imu_b[3];
  wxr[3] = omega_b[1] * r_imu_b[2] - omega_b[2] * r_imu_b[1];
  wxwxr[1] = omega_b[2] * wxr[3] - omega_b[3] * wxr[2];
  wxwxr[2] = omega_b[3] * wxr[1] - omega_b[1] * wxr[3];
  wxwxr[3] = omega_b[1] * wxr[2] - omega_b[2] * wxr[1];
  f_true_b[1] = f_cm[1] + alpha_xr[1] + wxwxr[1] + df_flex_b[1];
  f_true_b[2] = f_cm[2] + alpha_xr[2] + wxwxr[2] + df_flex_b[2];
  f_true_b[3] = f_cm[3] + alpha_xr[3] + wxwxr[3] + df_flex_b[3];

  // C_sb * f_true_b and C_sb * (omega_b + domega_flex_b) (explicit scalarization)
  f_csb[1] = C_sb[1, 1] * f_true_b[1] + C_sb[1, 2] * f_true_b[2] + C_sb[1, 3] * f_true_b[3];
  f_csb[2] = C_sb[2, 1] * f_true_b[1] + C_sb[2, 2] * f_true_b[2] + C_sb[2, 3] * f_true_b[3];
  f_csb[3] = C_sb[3, 1] * f_true_b[1] + C_sb[3, 2] * f_true_b[2] + C_sb[3, 3] * f_true_b[3];
  w_csb[1] = C_sb[1, 1] * (omega_b[1] + domega_flex_b[1]) + C_sb[1, 2] * (omega_b[2] + domega_flex_b[2]) + C_sb[1, 3] * (omega_b[3] + domega_flex_b[3]);
  w_csb[2] = C_sb[2, 1] * (omega_b[1] + domega_flex_b[1]) + C_sb[2, 2] * (omega_b[2] + domega_flex_b[2]) + C_sb[2, 3] * (omega_b[3] + domega_flex_b[3]);
  w_csb[3] = C_sb[3, 1] * (omega_b[1] + domega_flex_b[1]) + C_sb[3, 2] * (omega_b[2] + domega_flex_b[2]) + C_sb[3, 3] * (omega_b[3] + domega_flex_b[3]);

  // Calibration matrix M_a/M_g, bias, and white noise
  f_s_raw[1] = M_a[1, 1] * f_csb[1] + M_a[1, 2] * f_csb[2] + M_a[1, 3] * f_csb[3] + b_a_total[1] + n_accel_s[1];
  f_s_raw[2] = M_a[2, 1] * f_csb[1] + M_a[2, 2] * f_csb[2] + M_a[2, 3] * f_csb[3] + b_a_total[2] + n_accel_s[2];
  f_s_raw[3] = M_a[3, 1] * f_csb[1] + M_a[3, 2] * f_csb[2] + M_a[3, 3] * f_csb[3] + b_a_total[3] + n_accel_s[3];
  w_s_raw[1] = M_g[1, 1] * w_csb[1] + M_g[1, 2] * w_csb[2] + M_g[1, 3] * w_csb[3] + b_g_total[1] + n_gyro_s[1];
  w_s_raw[2] = M_g[2, 1] * w_csb[1] + M_g[2, 2] * w_csb[2] + M_g[2, 3] * w_csb[3] + b_g_total[2] + n_gyro_s[2];
  w_s_raw[3] = M_g[3, 1] * w_csb[1] + M_g[3, 2] * w_csb[2] + M_g[3, 3] * w_csb[3] + b_g_total[3] + n_gyro_s[3];

  // Saturation detection & clamping
  f_max_abs = max(abs(f_s_raw[1]), max(abs(f_s_raw[2]), abs(f_s_raw[3])));
  w_max_abs = max(abs(w_s_raw[1]), max(abs(w_s_raw[2]), abs(w_s_raw[3])));
  sat_a_raw = if noEvent(f_max_abs > accel_range_mps2) then 1.0 else 0.0;
  sat_g_raw = if noEvent(w_max_abs > gyro_range_rad_s) then 1.0 else 0.0;
  sat_accel = enabled * sat_a_raw;
  sat_gyro = enabled * sat_g_raw;

  f_s_clip[1] = min(max(f_s_raw[1], -accel_range_mps2), accel_range_mps2);
  f_s_clip[2] = min(max(f_s_raw[2], -accel_range_mps2), accel_range_mps2);
  f_s_clip[3] = min(max(f_s_raw[3], -accel_range_mps2), accel_range_mps2);
  w_s_clip[1] = min(max(w_s_raw[1], -gyro_range_rad_s), gyro_range_rad_s);
  w_s_clip[2] = min(max(w_s_raw[2], -gyro_range_rad_s), gyro_range_rad_s);
  w_s_clip[3] = min(max(w_s_raw[3], -gyro_range_rad_s), gyro_range_rad_s);

  // Rotate back to body frame (C_bs = C_sb^T)
  f_body_err[1] = C_sb[1, 1] * f_s_clip[1] + C_sb[2, 1] * f_s_clip[2] + C_sb[3, 1] * f_s_clip[3];
  f_body_err[2] = C_sb[1, 2] * f_s_clip[1] + C_sb[2, 2] * f_s_clip[2] + C_sb[3, 2] * f_s_clip[3];
  f_body_err[3] = C_sb[1, 3] * f_s_clip[1] + C_sb[2, 3] * f_s_clip[2] + C_sb[3, 3] * f_s_clip[3];
  w_body_err[1] = C_sb[1, 1] * w_s_clip[1] + C_sb[2, 1] * w_s_clip[2] + C_sb[3, 1] * w_s_clip[3];
  w_body_err[2] = C_sb[1, 2] * w_s_clip[1] + C_sb[2, 2] * w_s_clip[2] + C_sb[3, 2] * w_s_clip[3];
  w_body_err[3] = C_sb[1, 3] * w_s_clip[1] + C_sb[2, 3] * w_s_clip[2] + C_sb[3, 3] * w_s_clip[3];

  f_meas_b[1] = enabled * f_body_err[1] + (1.0 - enabled) * f_cm[1];
  f_meas_b[2] = enabled * f_body_err[2] + (1.0 - enabled) * f_cm[2];
  f_meas_b[3] = enabled * f_body_err[3] + (1.0 - enabled) * f_cm[3];
  omega_meas_b[1] = enabled * w_body_err[1] + (1.0 - enabled) * omega_b[1];
  omega_meas_b[2] = enabled * w_body_err[2] + (1.0 - enabled) * omega_b[2];
  omega_meas_b[3] = enabled * w_body_err[3] + (1.0 - enabled) * omega_b[3];
end IMUSensor;
