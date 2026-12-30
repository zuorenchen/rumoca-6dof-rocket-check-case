within RocketModel.Vehicle;
package BarrowmanAero "Parameterized Mach drag and Barrowman lifting/fin surface aerodynamics about instantaneous CM"
  import Tbl = RocketModel.Vehicle.Table1D;

  function surfaceWrench "Compute {Fx, Fy, Fz, Mx, My, Mz} [N, N*m] in aerospace body frame (+x nose) about CM"
    input Real v_rel_b[3];
    input Real omega_rel_b[3];
    input Real rho;
    input Real a_sound;
    input Real mach_min;
    input Real inv_dmach;
    input Real S_k;
    input Real L_k;
    input Real x_cm_cdm;
    input Real clalpha_tab[32];
    input Real xcp_cdm_tab[32];
    input Real clf_cant_tab[32];
    input Real cld_tab[32];
    output Real w_out[6];
  protected
    Real a_safe;
    Real v0_tot;
    Real mach0;
    Real xcp_cdm;
    Real dx_cp;
    Real vx; Real vy; Real vz;
    Real v_lat;
    Real v_tot;
    Real mach_s;
    Real q_s;
    Real alpha_s;
    Real clalpha_s;
    Real clf_cant_s;
    Real cld_s;
    Real lift_over_vlat;
    Real Fy; Real Fz;
    Real Mx; Real My; Real Mz;
  algorithm
    a_safe := if a_sound > 1.0 then a_sound else 1.0;
    v0_tot := sqrt(v_rel_b[1] * v_rel_b[1] + v_rel_b[2] * v_rel_b[2] + v_rel_b[3] * v_rel_b[3] + 1.0e-24);
    mach0 := v0_tot / a_safe;
    xcp_cdm := Tbl.interp32(mach0, mach_min, inv_dmach, xcp_cdm_tab);
    dx_cp := xcp_cdm - x_cm_cdm;

    // Local air-relative velocity at surface CP: v_rel_b + omega_rel_b x {dx_cp, 0, 0}
    vx := v_rel_b[1];
    vy := v_rel_b[2] + omega_rel_b[3] * dx_cp;
    vz := v_rel_b[3] - omega_rel_b[2] * dx_cp;

    v_lat := sqrt(vy * vy + vz * vz + 1.0e-24);
    v_tot := sqrt(vx * vx + vy * vy + vz * vz + 1.0e-24);
    mach_s := v_tot / a_safe;
    q_s := 0.5 * rho * v_tot * v_tot;

    // Exact smooth identity: atan2(v_lat, vx) == arccos(vx / v_tot) on [0, pi] with no singularity at alpha = 0
    alpha_s := atan2(v_lat, vx);
    clalpha_s := Tbl.interp32(mach_s, mach_min, inv_dmach, clalpha_tab);
    lift_over_vlat := q_s * S_k * clalpha_s * alpha_s / v_lat;

    Fy := -lift_over_vlat * vy;
    Fz := -lift_over_vlat * vz;

    clf_cant_s := Tbl.interp32(mach_s, mach_min, inv_dmach, clf_cant_tab);
    cld_s := Tbl.interp32(mach_s, mach_min, inv_dmach, cld_tab);

    Mx := q_s * S_k * L_k * clf_cant_s
      - 0.25 * rho * v_tot * S_k * L_k * L_k * cld_s * omega_rel_b[1];
    My := -dx_cp * Fz;
    Mz :=  dx_cp * Fy;

    w_out := {0.0, Fy, Fz, Mx, My, Mz};
  end surfaceWrench;

end BarrowmanAero;
