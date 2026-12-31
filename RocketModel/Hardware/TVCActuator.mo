within RocketModel.Hardware;
model TVCActuator "Toggleable two-axis gimbaled-nozzle TVC actuator with 1st-order LPF and cone saturation"
  import Constants = RocketModel.Constants;
  import VehicleNESC = RocketModel.Generated.VehicleNESC;

  // Toggleable actuator parameters (defaults: 5 Hz 1st-order LPF, +/-15 deg cone clamp)
  // NOTE: Blend with `enabled`/`cone_clamp` arithmetically so Rumoca 0.11.1 keeps runtime p[] slots.
  parameter Real enabled = 1.0 "1 = TVC actuator enabled, 0 = disabled (zero wrench)";
  parameter Real cutoff_hz = VehicleNESC.tvc_cutoff_hz "1st-order LPF corner frequency [Hz]";
  parameter Real max_gimbal_deg = VehicleNESC.tvc_max_gimbal_deg "Maximum gimbal deflection angle [deg]";
  parameter Real cone_clamp = VehicleNESC.tvc_cone_clamp "1 = circular cone saturation, 0 = per-axis box clamp";
  parameter Real x_noz_s1 = VehicleNESC.s1_x_noz_vrs_m "Stage 1 nozzle hinge station aft of nose [m] (VRS)";
  parameter Real x_noz_s2 = VehicleNESC.s2_x_noz_vrs_m "Stage 2 nozzle hinge station aft of nose [m] (VRS)";
  parameter Real delta_start[2] = {0.0, 0.0} "Initial gimbal angles {delta_y, delta_z} [rad]";

  // Driven by parent plant (not declared `input` so component flattening stays balanced in Rumoca)
  Real delta_cmd[2] "Commanded gimbal angles {delta_y, delta_z} [rad]";
  Real thrust_n "Instantaneous axial thrust magnitude [N]";
  Real x_cm "Longitudinal CM station aft of nose [m] (VRS +X aft)";
  Real staged_cmd "0 = Stage 1 attached, 1 = Stage 1 jettisoned";
  Real theta_noz_flex[2] "Structural bending slope perturbation at nozzle {dy, dz} [rad]";

  // Continuous actuator states: achieved gimbal angles [delta_y, delta_z] [rad]
  Real delta[2](start = delta_start, each fixed = true) "Achieved gimbal angles [rad]";

  // Outputs
  Real delta_cmd_sat[2] "Saturated gimbal command [rad]";
  Real delta_eff[2] "Saturated achieved gimbal angles used for wrench [rad]";
  Real l_tvc "Positive CM-to-nozzle moment arm x_noz - x_cm [m]";
  Real F_ctrl_b[3] "Incremental TVC control force in body frame [N] (incl. cosine loss)";
  Real M_ctrl_b[3] "TVC control moment about CM in body frame [N*m]";

protected
  Real omega_rad_s;
  Real max_rad;
  Real cmd_sq;
  Real cmd_scale;
  Real cmd_box[2];
  Real eff_sq;
  Real eff_scale;
  Real eff_box[2];
  Real cy; Real sy;
  Real cz; Real sz;
  Real dy_tot; Real dz_tot;
  Real x_noz;
  Real t_pos;

equation
  omega_rad_s = 2.0 * Constants.pi * cutoff_hz;
  max_rad = max_gimbal_deg * Constants.deg2rad;

  // Saturate gimbal command (arithmetic parameter blend prevents Rumoca constant folding)
  cmd_sq = delta_cmd[1] * delta_cmd[1] + delta_cmd[2] * delta_cmd[2];
  cmd_scale = max_rad / sqrt(max(cmd_sq, max_rad * max_rad));
  cmd_box[1] = min(max(delta_cmd[1], -max_rad), max_rad);
  cmd_box[2] = min(max(delta_cmd[2], -max_rad), max_rad);
  delta_cmd_sat[1] = enabled * (cone_clamp * (delta_cmd[1] * cmd_scale) + (1.0 - cone_clamp) * cmd_box[1]);
  delta_cmd_sat[2] = enabled * (cone_clamp * (delta_cmd[2] * cmd_scale) + (1.0 - cone_clamp) * cmd_box[2]);

  // 1st-order LPF actuator dynamics
  der(delta[1]) = omega_rad_s * (delta_cmd_sat[1] - delta[1]);
  der(delta[2]) = omega_rad_s * (delta_cmd_sat[2] - delta[2]);

  // Saturate achieved angle for wrench computation
  eff_sq = delta[1] * delta[1] + delta[2] * delta[2];
  eff_scale = max_rad / sqrt(max(eff_sq, max_rad * max_rad));
  eff_box[1] = min(max(delta[1], -max_rad), max_rad);
  eff_box[2] = min(max(delta[2], -max_rad), max_rad);
  delta_eff[1] = enabled * (cone_clamp * (delta[1] * eff_scale) + (1.0 - cone_clamp) * eff_box[1]);
  delta_eff[2] = enabled * (cone_clamp * (delta[2] * eff_scale) + (1.0 - cone_clamp) * eff_box[2]);

  // Incremental wrench relative to axial +T along +x_b (includes structural nozzle rotation)
  t_pos = enabled * max(thrust_n, 0.0);
  dy_tot = delta_eff[1] + theta_noz_flex[1];
  dz_tot = delta_eff[2] + theta_noz_flex[2];
  cy = cos(dy_tot);
  sy = sin(dy_tot);
  cz = cos(dz_tot);
  sz = sin(dz_tot);
  F_ctrl_b[1] = t_pos * (cy * cz - 1.0);
  F_ctrl_b[2] = -t_pos * cy * sz;
  F_ctrl_b[3] = t_pos * sy;

  x_noz = if noEvent(staged_cmd > 0.5) then x_noz_s2 else x_noz_s1;
  l_tvc = x_noz - x_cm;
  M_ctrl_b[1] = 0.0;
  M_ctrl_b[2] = l_tvc * F_ctrl_b[3];
  M_ctrl_b[3] = -l_tvc * F_ctrl_b[2];
end TVCActuator;
