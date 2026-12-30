within RocketModel.Plant;
model RocketPlant6DOF "Minimal 14-state variable-mass 6-DoF rocket plant extending RigidBodyBase6DOF"
  import Prop = RocketModel.Vehicle.Propulsion;
  import MassProp = RocketModel.Vehicle.MassProperties;
  import Aero = RocketModel.Vehicle.Aero;

  // Defaults = NESC Case 17 initial conditions in SI
  extends RigidBodyBase6DOF(
    v_start = {0.1, Constants.omega_e * Constants.re, 0.0},
    omega_start = {0.0, -Constants.omega_e, 0.0});

  // Rocket-specific parameters (keep use_smooth_aero last for CasADi/JAX index stability)
  parameter Real m_start = 314000.0 "Initial active vehicle mass [kg]";
  parameter Real k_jet = 0.5 "Exhaust angular-momentum loss fraction (0.5 per NESC Case 17)";
  parameter Real use_smooth_aero = 0.0 "0 = exact NESC tables, 1 = smooth C-inf surrogate";

  // External zero-delay control inputs (scalarized for 9-channel CasADi/JAX ODE AD)
  input Real stage1_cmd = 0.0 "Stage 1 firing flag [0..1]";
  input Real stage2_cmd = 0.0 "Stage 2 firing flag [0..1]";
  input Real staged_cmd = 0.0 "0 = Stage 1 attached, 1 = Stage 1 jettisoned";
  input Real F_ctrl_bx = 0.0 "Ideal external control force X in body frame [N]";
  input Real F_ctrl_by = 0.0 "Ideal external control force Y in body frame [N]";
  input Real F_ctrl_bz = 0.0 "Ideal external control force Z in body frame [N]";
  input Real M_ctrl_bx = 0.0 "Ideal external control moment L in body frame [N*m]";
  input Real M_ctrl_by = 0.0 "Ideal external control moment M in body frame [N*m]";
  input Real M_ctrl_bz = 0.0 "Ideal external control moment N in body frame [N*m]";

  // 14th continuous state (slot 13): active vehicle mass
  Real m(start = m_start, fixed = true) "Active vehicle mass [kg]";

  // Rocket-specific telemetry outputs (SI units)
  output Real alpha_deg "Angle of attack [deg]";
  output Real beta_deg "Sideslip angle [deg]";
  output Real M_aero_cm_b[3] "Aerodynamic body moment about CM [N*m]";
  output Real F_thrust_x "Axial thrust force [N]";
  output Real J_diag[3] "Principal moments of inertia [kg*m^2]";
  output Real dxcg_fwd "CM offset forward of MRC [m]";

protected
  Real ang[3];
  Real mdot_pos;
  Real Jdot_diag[3];
  Real M_tot_b[3];
  Real jet_term[3];

equation
  // Aero angles
  ang = Aero.aeroAnglesDeg(v_rel_b);
  alpha_deg = ang[1];
  beta_deg = ang[2];

  // Propulsion & variable mass properties
  F_thrust_x = Prop.thrustX(stage1_cmd, stage2_cmd);
  mdot_pos = Prop.massFlowRate(stage1_cmd, stage2_cmd);
  J_diag = MassProp.inertiaDiag(m, staged_cmd);
  Jdot_diag = MassProp.inertiaRateDiag(m, staged_cmd, mdot_pos);
  dxcg_fwd = MassProp.cmWrtMrcX(m, staged_cmd);

  // Aerodynamics transferred from MRC to CM
  F_aero_b = Aero.aeroForceBody(v_rel_b, qbar_Pa, use_smooth_aero);
  M_aero_cm_b = Aero.aeroMomentCmBody(v_rel_b, qbar_Pa, F_aero_b, dxcg_fwd, use_smooth_aero);

  // Jet damping: J*omega_dot = M - omega x (J*omega) - (1 - k_jet)*Jdot*omega
  M_tot_b = {M_aero_cm_b[1] + M_ctrl_bx, M_aero_cm_b[2] + M_ctrl_by, M_aero_cm_b[3] + M_ctrl_bz};
  jet_term = {
    (1.0 - k_jet) * Jdot_diag[1] * omega_b[1],
    (1.0 - k_jet) * Jdot_diag[2] * omega_b[2],
    (1.0 - k_jet) * Jdot_diag[3] * omega_b[3]
  };

  // Bind RigidBodyBase6DOF extension hooks
  mass_inst = m;
  J_body = J_diag;
  F_tot_b = {F_thrust_x + F_aero_b[1] + F_ctrl_bx, F_aero_b[2] + F_ctrl_by, F_aero_b[3] + F_ctrl_bz};
  M_net_b = {M_tot_b[1] - jet_term[1], M_tot_b[2] - jet_term[2], M_tot_b[3] - jet_term[3]};

  // Mass depletion ODE
  der(m) = -mdot_pos;
end RocketPlant6DOF;
