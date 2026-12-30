within RocketModel.Environment;
package USStandardAtmosphere1976 "7-layer analytic US Standard Atmosphere 1976 with NESC rho=0 above 86 km"
  import Constants = RocketModel.Constants;

  constant Real g0_over_R = 0.03416319473631037 "g0_us76 / R_air [K/m]";

  // Geopotential layer base heights [m]
  constant Real H0 = 0.0;
  constant Real H1 = 11000.0;
  constant Real H2 = 20000.0;
  constant Real H3 = 32000.0;
  constant Real H4 = 47000.0;
  constant Real H5 = 51000.0;
  constant Real H6 = 71000.0;
  constant Real H7 = 84852.0;

  // Lapse rates [K/m]
  constant Real L0 = -0.0065;
  constant Real L2 =  0.0010;
  constant Real L3 =  0.0028;
  constant Real L5 = -0.0028;
  constant Real L6 = -0.0020;

  // Base temperatures [K]
  constant Real T0 = 288.15;
  constant Real T1 = 216.65;
  constant Real T2 = 216.65;
  constant Real T3 = 228.65;
  constant Real T4 = 270.65;
  constant Real T5 = 270.65;
  constant Real T6 = 214.65;
  constant Real T7 = 186.946;

  // Base pressures [Pa]
  constant Real P0 = 101325.0;
  constant Real P1 = 22632.063973462911;
  constant Real P2 = 5474.8886696777736;
  constant Real P3 = 868.01868475522781;
  constant Real P4 = 110.9063055549659;
  constant Real P5 = 66.938873118687269;
  constant Real P6 = 3.9564204280407251;
  constant Real P7 = 0.37338358997621529;

  function hSafe "Clamp geometric altitude away from the -r0 singularity [m]"
    input Real h_m;
    output Real h_safe;
  algorithm
    h_safe := if h_m > -Constants.r0_us76 + 1.0 then h_m else -Constants.r0_us76 + 1.0;
  end hSafe;

  function geopotentialAlt "Geometric altitude h [m] -> clamped geopotential altitude H [m]"
    input Real h_m;
    output Real H_m;
  protected
    Real h_safe;
    Real H_raw;
  algorithm
    h_safe := hSafe(h_m);
    H_raw := (Constants.r0_us76 * h_safe) / (Constants.r0_us76 + h_safe);
    H_m := if H_raw < 0.0 then 0.0 elseif H_raw > H7 then H7 else H_raw;
  end geopotentialAlt;

  function temperatureRaw "Unclipped ambient temperature [K] (>0 everywhere for AD safety)"
    input Real h_m;
    output Real T_K;
  protected
    Real H;
  algorithm
    H := geopotentialAlt(h_m);
    T_K := if H <= H1 then T0 + L0 * (H - H0)
      elseif H <= H2 then T1
      elseif H <= H3 then T2 + L2 * (H - H2)
      elseif H <= H4 then T3 + L3 * (H - H3)
      elseif H <= H5 then T4
      elseif H <= H6 then T5 + L5 * (H - H5)
      else T6 + L6 * (H - H6);
  end temperatureRaw;

  function pressureRaw "Unclipped ambient pressure [Pa] (>0 everywhere)"
    input Real h_m;
    output Real P_Pa;
  protected
    Real H;
    Real t0; Real t2; Real t3; Real t5; Real t6;
  algorithm
    H := geopotentialAlt(h_m);
    t0 := T0 + L0 * (H - H0);
    t2 := T2 + L2 * (H - H2);
    t3 := T3 + L3 * (H - H3);
    t5 := T5 + L5 * (H - H5);
    t6 := T6 + L6 * (H - H6);
    P_Pa := if H <= H1 then P0 * (T0 / t0) ^ (g0_over_R / L0)
      elseif H <= H2 then P1 * exp(-g0_over_R * (H - H1) / T1)
      elseif H <= H3 then P2 * (T2 / t2) ^ (g0_over_R / L2)
      elseif H <= H4 then P3 * (T3 / t3) ^ (g0_over_R / L3)
      elseif H <= H5 then P4 * exp(-g0_over_R * (H - H4) / T4)
      elseif H <= H6 then P5 * (T5 / t5) ^ (g0_over_R / L5)
      else P6 * (T6 / t6) ^ (g0_over_R / L6);
  end pressureRaw;

  function speedOfSoundRaw "Unclipped speed of sound [m/s] (>0 everywhere for AD safety)"
    input Real h_m;
    output Real a_sound;
  algorithm
    a_sound := sqrt(Constants.gamma_air * Constants.R_air * temperatureRaw(h_m));
  end speedOfSoundRaw;

  function temperature "Ambient temperature [K], zeroed above 86 km (NESC Case 17)"
    input Real h_m;
    output Real T_K;
  algorithm
    T_K := if h_m > Constants.atmos_cutoff_m then 0.0 else temperatureRaw(h_m);
  end temperature;

  function pressure "Ambient pressure [Pa], zeroed above 86 km (NESC Case 17)"
    input Real h_m;
    output Real P_Pa;
  algorithm
    P_Pa := if h_m > Constants.atmos_cutoff_m then 0.0 else pressureRaw(h_m);
  end pressure;

  function density "Ambient air density [kg/m^3], zeroed above 86 km (NESC Case 17)"
    input Real h_m;
    output Real rho;
  algorithm
    rho := if h_m > Constants.atmos_cutoff_m then 0.0 else pressureRaw(h_m) / (Constants.R_air * temperatureRaw(h_m));
  end density;

  function speedOfSound "Speed of sound [m/s], zeroed above 86 km (NESC Case 17)"
    input Real h_m;
    output Real a_sound;
  algorithm
    a_sound := if h_m > Constants.atmos_cutoff_m then 0.0 else speedOfSoundRaw(h_m);
  end speedOfSound;

  function machNumber "Mach number, zeroed above 86 km without dividing by zero"
    input Real tas_m_s;
    input Real h_m;
    output Real mach;
  algorithm
    mach := if h_m > Constants.atmos_cutoff_m then 0.0 else tas_m_s / speedOfSoundRaw(h_m);
  end machNumber;
end USStandardAtmosphere1976;
