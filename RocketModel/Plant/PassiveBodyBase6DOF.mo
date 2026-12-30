within RocketModel.Plant;
partial model PassiveBodyBase6DOF "Shared constant-mass passive drag body extending RigidBodyBase6DOF"
  extends RigidBodyBase6DOF;

  parameter Real mass_kg = Constants.slug2kg "Body mass [kg] (1 slug default)";
  parameter Real S_ref_m2 = 0.1963495 * Constants.ft2m * Constants.ft2m "Reference area [m^2]";
  parameter Real CD = 0.0 "Constant drag coefficient";

  output Real M_aero_b[3] "Aerodynamic body moment [N*m]";

equation
  mass_inst = mass_kg;
  // Smooth isotropic drag: -0.5 * rho * S * CD * |v_rel| * v_rel
  F_aero_b = (-0.5 * rho_kg_m3 * S_ref_m2 * CD * tas_m_s) * v_rel_b;
  F_tot_b = F_aero_b;
  M_net_b = M_aero_b;
end PassiveBodyBase6DOF;
