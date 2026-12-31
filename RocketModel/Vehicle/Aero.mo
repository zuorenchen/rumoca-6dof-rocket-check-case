within RocketModel.Vehicle;
package Aero "Clamped 1-D aero lookup tables from twostage_aero.dml with optional smooth mode"
  import Constants = RocketModel.Constants;

  constant Real S_ref = 7.0 "Reference area [m^2]";
  constant Real c_bar = 3.0 "Longitudinal reference length [m]";
  constant Real b_span = 3.0 "Lateral reference length [m]";

  function linterpEven11 "Clamped linear interpolation on uniform grid [-10, -8, ..., 10]"
    input Real x;
    input Real y1; input Real y2; input Real y3; input Real y4;
    input Real y5; input Real y6; input Real y7; input Real y8;
    input Real y9; input Real y10; input Real y11;
    output Real y;
  algorithm
    y := if x <= -10.0 then y1
      elseif x <= -8.0 then y1  + (y2  - y1 ) * (x + 10.0) * 0.5
      elseif x <= -6.0 then y2  + (y3  - y2 ) * (x +  8.0) * 0.5
      elseif x <= -4.0 then y3  + (y4  - y3 ) * (x +  6.0) * 0.5
      elseif x <= -2.0 then y4  + (y5  - y4 ) * (x +  4.0) * 0.5
      elseif x <=  0.0 then y5  + (y6  - y5 ) * (x +  2.0) * 0.5
      elseif x <=  2.0 then y6  + (y7  - y6 ) * (x -  0.0) * 0.5
      elseif x <=  4.0 then y7  + (y8  - y7 ) * (x -  2.0) * 0.5
      elseif x <=  6.0 then y8  + (y9  - y8 ) * (x -  4.0) * 0.5
      elseif x <=  8.0 then y9  + (y10 - y9 ) * (x -  6.0) * 0.5
      elseif x <= 10.0 then y10 + (y11 - y10) * (x -  8.0) * 0.5
      else y11;
  end linterpEven11;

  function linterpEven3 "Clamped linear interpolation on uniform grid [-20, 0, 20]"
    input Real x;
    input Real y1; input Real y2; input Real y3;
    output Real y;
  algorithm
    y := if x <= -20.0 then y1
      elseif x <=  0.0 then y1 + (y2 - y1) * (x + 20.0) * 0.05
      elseif x <= 20.0 then y2 + (y3 - y2) * (x -  0.0) * 0.05
      else y3;
  end linterpEven3;

  function coeffCL "Lift coefficient CL(alpha_deg)"
    input Real alpha_deg;
    input Real use_smooth;
    output Real CL;
  protected
    Real tab;
    Real ac;
    Real sm;
  algorithm
    tab := linterpEven11(
      alpha_deg,
      -1.6, -1.0, -0.73, -0.49, -0.24, 0.0, 0.24, 0.49, 0.73, 1.0, 1.6);
    ac := 10.0 * tanh(alpha_deg / 10.0);
    sm := 0.12 * ac + 0.0004 * ac * ac * ac;
    CL := if use_smooth > 0.5 then sm else tab;
  end coeffCL;

  function coeffCD "Drag coefficient CD(alphaT_deg)"
    input Real alphaT_deg;
    input Real use_smooth;
    output Real CD;
  protected
    Real tab;
    Real ac;
    Real sm;
  algorithm
    tab := linterpEven11(
      alphaT_deg,
      0.48, 0.38, 0.31, 0.25, 0.23, 0.21, 0.23, 0.25, 0.31, 0.38, 0.48);
    ac := 10.0 * tanh(alphaT_deg / 10.0);
    sm := 0.21 + 0.0027 * ac * ac;
    CD := if use_smooth > 0.5 then sm else tab;
  end coeffCD;

  function coeffCY "Sideforce coefficient CY(beta_deg)"
    input Real beta_deg;
    input Real use_smooth;
    output Real CY;
  protected
    Real tab;
    Real bc;
    Real sm;
  algorithm
    tab := linterpEven11(
      beta_deg,
      1.6, 1.0, 0.73, 0.49, 0.24, 0.0, -0.24, -0.49, -0.73, -1.0, -1.6);
    bc := 10.0 * tanh(beta_deg / 10.0);
    sm := -(0.12 * bc + 0.0004 * bc * bc * bc);
    CY := if use_smooth > 0.5 then sm else tab;
  end coeffCY;

  function coeffCm "Pitching moment coefficient Cm(alpha_deg) about MRC"
    input Real alpha_deg;
    input Real use_smooth;
    output Real Cm;
  protected
    Real tab;
    Real sm;
  algorithm
    tab := linterpEven3(alpha_deg, 0.6, 0.0, -0.6);
    sm := -0.6 * tanh(alpha_deg / 20.0);
    Cm := if use_smooth > 0.5 then sm else tab;
  end coeffCm;

  function coeffCn "Yawing moment coefficient Cn(beta_deg) about MRC"
    input Real beta_deg;
    input Real use_smooth;
    output Real Cn;
  protected
    Real tab;
    Real sm;
  algorithm
    tab := linterpEven3(beta_deg, -0.6, 0.0, 0.6);
    sm := 0.6 * tanh(beta_deg / 20.0);
    Cn := if use_smooth > 0.5 then sm else tab;
  end coeffCn;

  function aeroAnglesDeg "Aircraft-sense {alpha_deg, beta_deg, alphaT_deg} from body airspeed"
    input Real v_rel_b[3];
    output Real angles[3];
  protected
    Real u; Real v; Real w;
    Real V;
    Real s_beta;
    Real s_beta_c;
    Real alpha_d;
    Real beta_d;
    Real alphaT_d;
  algorithm
    u := v_rel_b[1];
    v := v_rel_b[2];
    w := v_rel_b[3];
    V := sqrt(u * u + v * v + w * w);
    alpha_d := atan2(w, u) * Constants.rad2deg;
    s_beta := if V > 1.0e-12 then v / V else 0.0;
    s_beta_c := if s_beta > 1.0 then 1.0 elseif s_beta < -1.0 then -1.0 else s_beta;
    beta_d := asin(s_beta_c) * Constants.rad2deg;
    alphaT_d := sqrt(alpha_d * alpha_d + beta_d * beta_d + 1.0e-30);
    angles := {alpha_d, beta_d, alphaT_d};
  end aeroAnglesDeg;

  function aeroForceBody "Aerodynamic body force {Fx, Fy, Fz} [N]"
    input Real v_rel_b[3];
    input Real qbar;
    input Real use_smooth;
    output Real F_b[3];
  protected
    Real ang[3];
    Real alpha_d; Real beta_d; Real alphaT_d;
    Real alpha_r;
    Real ca; Real sa;
    Real CL; Real CD; Real CY;
    Real qS;
  algorithm
    ang := aeroAnglesDeg(v_rel_b);
    alpha_d := ang[1]; beta_d := ang[2]; alphaT_d := ang[3];
    alpha_r := alpha_d * Constants.deg2rad;
    ca := cos(alpha_r);
    sa := sin(alpha_r);
    CL := coeffCL(alpha_d, use_smooth);
    CD := coeffCD(alphaT_d, use_smooth);
    CY := coeffCY(beta_d, use_smooth);
    qS := qbar * S_ref;
    F_b := {
      qS * (-CD * ca + CL * sa),
      qS * CY,
      qS * (-CD * sa - CL * ca)
    };
  end aeroForceBody;

  function aeroMomentCmBody "Aerodynamic body moment {L, M, N} [N*m] transferred from MRC to CM"
    input Real v_rel_b[3];
    input Real qbar;
    input Real F_aero_b[3];
    input Real dxcg_fwd;
    input Real use_smooth;
    output Real M_cm_b[3];
  protected
    Real ang[3];
    Real Cm; Real Cn;
    Real qS;
    Real My_mrc;
    Real Mz_mrc;
  algorithm
    ang := aeroAnglesDeg(v_rel_b);
    Cm := coeffCm(ang[1], use_smooth);
    Cn := coeffCn(ang[2], use_smooth);
    qS := qbar * S_ref;
    My_mrc := qS * c_bar * Cm;
    Mz_mrc := qS * b_span * Cn;
    // r_mrc/cm = {-dxcg_fwd, 0, 0}; cross(r_mrc/cm, F) = {0, dxcg_fwd * Fz, -dxcg_fwd * Fy}
    M_cm_b := {
      0.0,
      My_mrc + dxcg_fwd * F_aero_b[3],
      Mz_mrc - dxcg_fwd * F_aero_b[2]
    };
  end aeroMomentCmBody;

  function slenderForceBody "Axisymmetric finless slender launcher force {Fx, Fy, Fz} [N]"
    input Real v_rel_b[3];
    input Real qbar;
    input Real mach;
    input Real S_ref_in;
    input Real cn_alpha;
    input Real cd0_sub;
    input Real cd0_trans_amp;
    output Real F_b[3];
  protected
    Real u; Real v; Real w;
    Real V;
    Real sin_a; Real sin_b;
    Real alpha_t;
    Real dm;
    Real cd0;
    Real cd;
    Real qS;
    Real c_ax;
    Real cy; Real cz;
  algorithm
    u := v_rel_b[1];
    v := v_rel_b[2];
    w := v_rel_b[3];
    V := sqrt(u * u + v * v + w * w + 1.0e-12);
    sin_a := w / V;
    sin_b := v / V;
    alpha_t := sqrt(sin_a * sin_a + sin_b * sin_b + 1.0e-24);
    dm := (mach - 1.05) / 0.25;
    cd0 := cd0_sub + cd0_trans_amp * exp(-dm * dm);
    cd := cd0 + cn_alpha * alpha_t * alpha_t;
    c_ax := -cd;
    cy := -cn_alpha * sin_b;
    cz := -cn_alpha * sin_a;
    qS := qbar * S_ref_in;
    F_b := {qS * c_ax, qS * cy, qS * cz};
  end slenderForceBody;

  function slenderMomentCmBody "Moment about CM from normal force acting at x_cp_vrs [m]"
    input Real F_aero_b[3];
    input Real x_cm_vrs;
    input Real x_cp_vrs;
    output Real M_cm_b[3];
  protected
    Real x_cp_b;
  algorithm
    // r_cp/cm along +x_b = x_cm_vrs - x_cp_vrs (positive when CP forward of CM -> unstable)
    x_cp_b := x_cm_vrs - x_cp_vrs;
    M_cm_b := {0.0, -x_cp_b * F_aero_b[3], x_cp_b * F_aero_b[2]};
  end slenderMomentCmBody;
end Aero;
