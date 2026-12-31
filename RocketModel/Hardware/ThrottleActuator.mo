within RocketModel.Hardware;
model ThrottleActuator "Toggleable 1st-order liquid-engine throttle actuator with min/max clamping"
  // NOTE: Blend with `enabled` arithmetically so Rumoca 0.11.1 keeps runtime p[] slots.
  parameter Real enabled = 1.0 "1 = throttle dynamics active, 0 = pass-through 1.0";
  parameter Real min_throttle = 0.40 "Minimum active throttle fraction [0..1]";
  parameter Real tau_s = 0.05 "1st-order throttle lag time constant [s]";
  parameter Real throttle_start = 1.0 "Initial throttle state [0..1]";

  // Driven by parent plant (not declared `input` for Rumoca component flattening)
  Real throttle_cmd "Commanded throttle fraction [0..1]";
  Real engine_on "1.0 if either stage engine is commanded on, else 0.0";

  // Continuous actuator state
  Real throttle_state(start = throttle_start, fixed = true) "Achieved throttle fraction [0..1]";

  // Outputs
  Real throttle_target "Clamped target throttle [0..1]";
  Real throttle_eff "Effective throttle multiplier applied to thrust & mdot [0..1]";

protected
  Real inv_tau;
  Real cmd_clamped;

equation
  inv_tau = 1.0 / max(tau_s, 1.0e-3);
  cmd_clamped = min(max(throttle_cmd, min_throttle), 1.0);
  throttle_target = engine_on * cmd_clamped;
  der(throttle_state) = enabled * inv_tau * (throttle_target - throttle_state);
  throttle_eff = enabled * min(max(throttle_state, 0.0), 1.0) + (1.0 - enabled) * 1.0;
end ThrottleActuator;
