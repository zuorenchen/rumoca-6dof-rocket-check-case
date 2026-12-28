within RocketSim.Vehicle;
package Table1D "AD-safe clamped uniform-grid 1-D linear interpolation (C, CasADi MX, JAX jacfwd, Rust)"

  function interp32 "Clamped linear interpolation over 32 uniform knots: x_k = x_min + (k-1)/inv_dx"
    input Real x;
    input Real x_min;
    input Real inv_dx;
    input Real y_tab[32];
    output Real y;
  protected
    Real u;
    Real uc;
    Real kf;
    Real d;
    Real w;
  algorithm
    u := (x - x_min) * inv_dx;
    uc := if u < 0.0 then 0.0 else (if u > 31.0 then 31.0 else u);
    y := 0.0;
    for k in 1:32 loop
      kf := k - 1;
      d := sqrt((uc - kf) * (uc - kf) + 1.0e-24);
      w := if d < 1.0 then 1.0 - d else 0.0;
      y := y + y_tab[k] * w;
    end for;
  end interp32;

  function interp64 "Clamped linear interpolation over 64 uniform knots: x_k = x_min + (k-1)/inv_dx"
    input Real x;
    input Real x_min;
    input Real inv_dx;
    input Real y_tab[64];
    output Real y;
  protected
    Real u;
    Real uc;
    Real kf;
    Real d;
    Real w;
  algorithm
    u := (x - x_min) * inv_dx;
    uc := if u < 0.0 then 0.0 else (if u > 63.0 then 63.0 else u);
    y := 0.0;
    for k in 1:64 loop
      kf := k - 1;
      d := sqrt((uc - kf) * (uc - kf) + 1.0e-24);
      w := if d < 1.0 then 1.0 - d else 0.0;
      y := y + y_tab[k] * w;
    end for;
  end interp64;

  function interp128 "Clamped linear interpolation over 128 uniform knots: x_k = x_min + (k-1)/inv_dx"
    input Real x;
    input Real x_min;
    input Real inv_dx;
    input Real y_tab[128];
    output Real y;
  protected
    Real u;
    Real uc;
    Real kf;
    Real d;
    Real w;
  algorithm
    u := (x - x_min) * inv_dx;
    uc := if u < 0.0 then 0.0 else (if u > 127.0 then 127.0 else u);
    y := 0.0;
    for k in 1:128 loop
      kf := k - 1;
      d := sqrt((uc - kf) * (uc - kf) + 1.0e-24);
      w := if d < 1.0 then 1.0 - d else 0.0;
      y := y + y_tab[k] * w;
    end for;
  end interp128;

end Table1D;
