within RocketModel.Vehicle;
package MassProperties "Linear stage-wise mass, inertia, and CM shift from twostage_inertia.dml"
  import VehicleNESC = RocketModel.Generated.VehicleNESC;

  // Stage 1 endpoints (Izz = Iyy per twostage_inertia.dml)
  constant Real s1_m_full = VehicleNESC.s1_m_full;
  constant Real s1_m_empty = VehicleNESC.s1_m_empty;
  constant Real s1_ixx_full = VehicleNESC.s1_ixx_full;
  constant Real s1_ixx_empty = VehicleNESC.s1_ixx_empty;
  constant Real s1_iyy_full = VehicleNESC.s1_iyy_full;
  constant Real s1_iyy_empty = VehicleNESC.s1_iyy_empty;
  constant Real s1_xcg_full = VehicleNESC.s1_xcg_full;
  constant Real s1_xcg_empty = VehicleNESC.s1_xcg_empty;
  constant Real s1_xmrc = VehicleNESC.s1_xmrc;

  // Stage 2 endpoints (Izz = Iyy per twostage_inertia.dml)
  constant Real s2_m_full = VehicleNESC.s2_m_full;
  constant Real s2_m_empty = VehicleNESC.s2_m_empty;
  constant Real s2_ixx_full = VehicleNESC.s2_ixx_full;
  constant Real s2_ixx_empty = VehicleNESC.s2_ixx_empty;
  constant Real s2_iyy_full = VehicleNESC.s2_iyy_full;
  constant Real s2_iyy_empty = VehicleNESC.s2_iyy_empty;
  constant Real s2_xcg_full = VehicleNESC.s2_xcg_full;
  constant Real s2_xcg_empty = VehicleNESC.s2_xcg_empty;
  constant Real s2_xmrc = VehicleNESC.s2_xmrc;

  function inertiaDiag "Principal moments of inertia {Ixx, Iyy, Izz} [kg*m^2]"
    input Real m;
    input Real staged_cmd;
    output Real J_diag[3];
  protected
    Real f1; Real f2;
    Real ixx1; Real iyy1;
    Real ixx2; Real iyy2;
    Real ixx; Real iyy;
  algorithm
    f1 := (m - s1_m_empty) / (s1_m_full - s1_m_empty);
    f2 := (m - s2_m_empty) / (s2_m_full - s2_m_empty);
    ixx1 := s1_ixx_empty + (s1_ixx_full - s1_ixx_empty) * f1;
    iyy1 := s1_iyy_empty + (s1_iyy_full - s1_iyy_empty) * f1;
    ixx2 := s2_ixx_empty + (s2_ixx_full - s2_ixx_empty) * f2;
    iyy2 := s2_iyy_empty + (s2_iyy_full - s2_iyy_empty) * f2;
    ixx := if staged_cmd > 0.5 then ixx2 else ixx1;
    iyy := if staged_cmd > 0.5 then iyy2 else iyy1;
    J_diag := {ixx, iyy, iyy};
  end inertiaDiag;

  function inertiaRateDiag "Rate of change {dIxx/dt, dIyy/dt, dIzz/dt} [kg*m^2/s] given mdot_pos >= 0"
    input Real m;
    input Real staged_cmd;
    input Real mdot_pos;
    output Real Jdot_diag[3];
  protected
    Real dm1; Real dm2;
    Real dIxx_dm1; Real dIyy_dm1;
    Real dIxx_dm2; Real dIyy_dm2;
    Real dIxx_dt; Real dIyy_dt;
  algorithm
    dm1 := s1_m_full - s1_m_empty;
    dm2 := s2_m_full - s2_m_empty;
    dIxx_dm1 := (s1_ixx_full - s1_ixx_empty) / dm1;
    dIyy_dm1 := (s1_iyy_full - s1_iyy_empty) / dm1;
    dIxx_dm2 := (s2_ixx_full - s2_ixx_empty) / dm2;
    dIyy_dm2 := (s2_iyy_full - s2_iyy_empty) / dm2;
    dIxx_dt := -mdot_pos * (if staged_cmd > 0.5 then dIxx_dm2 else dIxx_dm1);
    dIyy_dt := -mdot_pos * (if staged_cmd > 0.5 then dIyy_dm2 else dIyy_dm1);
    Jdot_diag := {dIxx_dt, dIyy_dt, dIyy_dt};
  end inertiaRateDiag;

  function cmWrtMrcX "Longitudinal CM position relative to MRC (+FWD) [m]"
    input Real m;
    input Real staged_cmd;
    output Real dxcg_fwd;
  protected
    Real f1; Real f2;
    Real xcg1; Real xcg2;
  algorithm
    f1 := (m - s1_m_empty) / (s1_m_full - s1_m_empty);
    f2 := (m - s2_m_empty) / (s2_m_full - s2_m_empty);
    xcg1 := s1_xcg_empty + (s1_xcg_full - s1_xcg_empty) * f1;
    xcg2 := s2_xcg_empty + (s2_xcg_full - s2_xcg_empty) * f2;
    dxcg_fwd := if staged_cmd > 0.5 then s2_xmrc - xcg2 else s1_xmrc - xcg1;
  end cmWrtMrcX;

  function cmXVrs "Clamped longitudinal CM station aft of nose [m] (VRS +X aft)"
    input Real m;
    input Real staged_cmd;
    output Real x_cm;
  protected
    Real f1_raw; Real f2_raw;
    Real f1; Real f2;
    Real xcg1; Real xcg2;
  algorithm
    f1_raw := (m - s1_m_empty) / (s1_m_full - s1_m_empty);
    f2_raw := (m - s2_m_empty) / (s2_m_full - s2_m_empty);
    f1 := min(max(f1_raw, 0.0), 1.0);
    f2 := min(max(f2_raw, 0.0), 1.0);
    xcg1 := s1_xcg_empty + (s1_xcg_full - s1_xcg_empty) * f1;
    xcg2 := s2_xcg_empty + (s2_xcg_full - s2_xcg_empty) * f2;
    x_cm := if staged_cmd > 0.5 then xcg2 else xcg1;
  end cmXVrs;

  function inertiaYY "Clamped transverse moment of inertia Iyy = Izz [kg*m^2]"
    input Real m;
    input Real staged_cmd;
    output Real iyy;
  protected
    Real f1_raw; Real f2_raw;
    Real f1; Real f2;
    Real iyy1; Real iyy2;
  algorithm
    f1_raw := (m - s1_m_empty) / (s1_m_full - s1_m_empty);
    f2_raw := (m - s2_m_empty) / (s2_m_full - s2_m_empty);
    f1 := min(max(f1_raw, 0.0), 1.0);
    f2 := min(max(f2_raw, 0.0), 1.0);
    iyy1 := s1_iyy_empty + (s1_iyy_full - s1_iyy_empty) * f1;
    iyy2 := s2_iyy_empty + (s2_iyy_full - s2_iyy_empty) * f2;
    iyy := if staged_cmd > 0.5 then iyy2 else iyy1;
  end inertiaYY;
end MassProperties;
