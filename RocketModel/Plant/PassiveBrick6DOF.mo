within RocketModel.Plant;
model PassiveBrick6DOF "Minimal 13-state passive asymmetric brick 6-DoF plant (NESC Cases 2 and 3)"
  // Defaults = NESC brick_inertia.dml and brick_aero.dml converted to SI
  extends PassiveBodyBase6DOF(
    mass_kg = 0.155404754 * Constants.slug2kg,
    S_ref_m2 = 0.22222 * Constants.ft2m * Constants.ft2m,
    CD = 0.0);

  function brickVeff "Clamp airspeed at 0.5 ft/s per brick_aero.dml"
    input Real tas;
    output Real v_eff;
  protected
    Real vmin;
  algorithm
    vmin := 0.5 * Constants.ft2m;
    v_eff := if tas < vmin then vmin else tas;
  end brickVeff;

  parameter Real Ixx = 0.00189422 * Constants.slug2kg * Constants.ft2m * Constants.ft2m;
  parameter Real Iyy = 0.006211019 * Constants.slug2kg * Constants.ft2m * Constants.ft2m;
  parameter Real Izz = 0.007194665 * Constants.slug2kg * Constants.ft2m * Constants.ft2m;
  parameter Real b_span_m = 0.33333 * Constants.ft2m "Reference span [m]";
  parameter Real c_bar_m = 0.66667 * Constants.ft2m "Reference chord [m]";
  parameter Real Clp = 0.0 "Roll damping derivative";
  parameter Real Cmq = 0.0 "Pitch damping derivative";
  parameter Real Cnr = 0.0 "Yaw damping derivative";

protected
  Real v_eff;

equation
  J_body = {Ixx, Iyy, Izz};
  v_eff = brickVeff(tas_m_s);
  M_aero_b = {
    qbar_Pa * S_ref_m2 * b_span_m * (b_span_m / (2.0 * v_eff)) * Clp * omega_b[1],
    qbar_Pa * S_ref_m2 * c_bar_m * (c_bar_m / (2.0 * v_eff)) * Cmq * omega_b[2],
    qbar_Pa * S_ref_m2 * b_span_m * (b_span_m / (2.0 * v_eff)) * Cnr * omega_b[3]
  };
end PassiveBrick6DOF;
