within RocketModel.Plant;
model PassiveSphere6DOF "Minimal 13-state passive sphere 6-DoF plant (NESC Cases 1, 4-10)"
  extends PassiveBodyBase6DOF;

  parameter Real I_sphere = 3.6 * Constants.slug2kg * Constants.ft2m * Constants.ft2m
    "Isotropic inertia [kg*m^2]";

equation
  J_body = {I_sphere, I_sphere, I_sphere};
  M_aero_b = {0.0, 0.0, 0.0};
end PassiveSphere6DOF;
