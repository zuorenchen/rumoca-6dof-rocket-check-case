within RocketSim.Plant;
model PassiveBrick6DOF "Minimal 13-state passive asymmetric brick 6-DoF plant (NESC Case 2)"
  // Defaults = NESC brick_inertia.dml converted to SI
  extends PassiveBodyBase6DOF(
    mass_kg = 0.155404754 * Constants.slug2kg,
    S_ref_m2 = 0.22222 * Constants.ft2m * Constants.ft2m,
    CD = 0.0);

  parameter Real Ixx = 0.00189422 * Constants.slug2kg * Constants.ft2m * Constants.ft2m;
  parameter Real Iyy = 0.006211019 * Constants.slug2kg * Constants.ft2m * Constants.ft2m;
  parameter Real Izz = 0.007194665 * Constants.slug2kg * Constants.ft2m * Constants.ft2m;

equation
  J_body = {Ixx, Iyy, Izz};
end PassiveBrick6DOF;
