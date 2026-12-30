within RocketModel.Navigation;
model StrapdownINS "16-state IMU-origin strapdown INS and GNSS lever-arm measurement model"
  import Constants = RocketModel.Constants;
  import Quat = RocketModel.Math.Quat;
  import GravityJ2 = RocketModel.Environment.GravityJ2;

  // Initial-state and model parameters
  parameter Real r_start[3] = {Constants.re, 0.0, 0.0} "Initial IMU ECI position [m]";
  parameter Real v_start[3] = {0.0, Constants.omega_e * Constants.re, 0.0} "Initial IMU ECI velocity [m/s]";
  parameter Real q_start[4] = {1.0, 0.0, 0.0, 0.0} "Initial body-to-ECI quaternion [w, x, y, z]";
  parameter Real b_g_start[3] = {0.0, 0.0, 0.0} "Initial gyro bias in body frame [rad/s]";
  parameter Real b_a_start[3] = {0.0, 0.0, 0.0} "Initial accelerometer bias in body frame [m/s^2]";
  parameter Real r_gps_wrt_imu_b[3] = {0.5, 0.0, -1.5} "Fixed GPS antenna offset wrt IMU in body frame [m]";
  parameter Real inv_tau_bg = 1.0 / 3600.0 "Inverse gyro bias Gauss-Markov correlation time [1/s]";
  parameter Real inv_tau_ba = 1.0 / 3600.0 "Inverse accel bias Gauss-Markov correlation time [1/s]";
  parameter Real qnorm_gain = 0.0 "Baumgarte quaternion norm stabilization gain [1/s]";
  parameter Real gravity_j2_scale = 1.0 "1 = WGS-84 J2 gravity, 0 = inverse-square 1/r^2";

  // External IMU specific-force and angular-rate inputs (scalarized for CasADi/JAX AD)
  input Real f_imu_bx = 0.0 "Measured body-X specific force [m/s^2]";
  input Real f_imu_by = 0.0 "Measured body-Y specific force [m/s^2]";
  input Real f_imu_bz = 0.0 "Measured body-Z specific force [m/s^2]";
  input Real omega_imu_bx = 0.0 "Measured body-X angular rate [rad/s]";
  input Real omega_imu_by = 0.0 "Measured body-Y angular rate [rad/s]";
  input Real omega_imu_bz = 0.0 "Measured body-Z angular rate [rad/s]";

  // 16 continuous nominal states: [r_imu_eci(3), v_imu_eci(3), q_ib(4), b_g(3), b_a(3)]
  Real r_imu_eci[3](start = r_start, each fixed = true) "IMU origin ECI position [m]";
  Real v_imu_eci[3](start = v_start, each fixed = true) "IMU origin ECI velocity [m/s]";
  Real q_ib[4](start = q_start, each fixed = true) "Body-to-ECI quaternion [w, x, y, z]";
  Real b_g[3](start = b_g_start, each fixed = true) "Gyro bias estimate in body frame [rad/s]";
  Real b_a[3](start = b_a_start, each fixed = true) "Accel bias estimate in body frame [m/s^2]";

  // GNSS antenna observation outputs (evaluated via refresh_algebraics / AD)
  output Real r_gps_eci[3] "Predicted GPS antenna ECI position [m]";
  output Real v_gps_eci[3] "Predicted GPS antenna ECI velocity [m/s]";
  output Real g_eci[3] "WGS-84 J2 gravitational acceleration at IMU [m/s^2]";

protected
  Real C_ib[3, 3];
  Real f_corr_b[3];
  Real omega_corr[3];
  Real wxr_b[3];

equation
  omega_corr = {
    omega_imu_bx - b_g[1],
    omega_imu_by - b_g[2],
    omega_imu_bz - b_g[3]
  };
  f_corr_b = {
    f_imu_bx - b_a[1],
    f_imu_by - b_a[2],
    f_imu_bz - b_a[3]
  };

  C_ib = Quat.toDCM(q_ib);
  g_eci = GravityJ2.accelECIModal(r_imu_eci, Constants.mu, gravity_j2_scale);

  // IMU-origin strapdown mechanization (no CM-shift jump at staging)
  der(r_imu_eci) = v_imu_eci;
  der(v_imu_eci) = C_ib * f_corr_b + g_eci;
  der(q_ib) = Quat.kinematics(q_ib, omega_corr, qnorm_gain);
  der(b_g) = -inv_tau_bg * b_g;
  der(b_a) = -inv_tau_ba * b_a;

  // Fixed structural GPS-to-IMU lever-arm observation model
  wxr_b = {
    omega_corr[2] * r_gps_wrt_imu_b[3] - omega_corr[3] * r_gps_wrt_imu_b[2],
    omega_corr[3] * r_gps_wrt_imu_b[1] - omega_corr[1] * r_gps_wrt_imu_b[3],
    omega_corr[1] * r_gps_wrt_imu_b[2] - omega_corr[2] * r_gps_wrt_imu_b[1]
  };
  r_gps_eci = r_imu_eci + C_ib * r_gps_wrt_imu_b;
  v_gps_eci = v_imu_eci + C_ib * wxr_b;
end StrapdownINS;
