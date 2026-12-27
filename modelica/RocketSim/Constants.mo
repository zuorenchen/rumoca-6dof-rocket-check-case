within RocketSim;
package Constants "WGS-84, J2 gravitation, US76 atmosphere, propulsion, and unit constants"
  constant Real pi = 3.14159265358979323846;
  constant Real deg2rad = pi / 180.0;
  constant Real rad2deg = 180.0 / pi;

  // WGS-84 ellipsoid & Earth rotation (NESC / WGS-84 standard)
  constant Real re = 6378137.0 "Equatorial radius [m]";
  constant Real inv_f = 298.257223563 "Inverse flattening";
  constant Real f = 1.0 / inv_f "Flattening";
  constant Real rp = re * (1.0 - f) "Polar radius [m]";
  constant Real e2 = f * (2.0 - f) "First eccentricity squared";
  constant Real ep2 = (re * re - rp * rp) / (rp * rp) "Second eccentricity squared";
  constant Real r_sphere = 6371007.1809 "Equal-surface-area spherical Earth radius [m]";
  constant Real omega_e = 7.292115e-5 "Sidereal rotation rate [rad/s]";

  // Gravitation (WGS-84 J2)
  constant Real mu = 3.986004418e14 "GM [m^3/s^2]";
  constant Real C20_bar = -4.84166774985e-4 "Normalized C2,0 harmonic";
  constant Real J2 = 1.082629821313305e-3 "Un-normalized J2 = -sqrt(5)*C20_bar";

  // Orbital constants (NASA Vol. II Table 73, GEM-T1 / DSES)
  constant Real mu_orb = 3.98600436e14 "Orbital Earth GM [m^3/s^2]";
  constant Real mu_sun = 1.3271244e20 "Sun GM [m^3/s^2]";
  constant Real mu_moon = 4.90266e12 "Moon GM [m^3/s^2]";
  constant Real omega_e_orb = 7.29211514670638e-5 "Orbital Earth sidereal rotation rate [rad/s]";
  constant Real inv_f_orb = 298.3 "Orbital reference ellipsoid inverse flattening";
  constant Real f_orb = 1.0 / inv_f_orb "Orbital reference ellipsoid flattening";
  constant Real rp_orb = re * (1.0 - f_orb) "Orbital reference ellipsoid polar radius [m]";
  constant Real e2_orb = f_orb * (2.0 - f_orb) "Orbital ellipsoid first eccentricity squared";
  constant Real ep2_orb = (re * re - rp_orb * rp_orb) / (rp_orb * rp_orb) "Orbital ellipsoid second eccentricity squared";
  constant Real jd_epoch_nesc_orb = 2454424.5 "NESC orbital epoch 2007/324:00:00:00 UTC [JD]";
  constant Real leap_s_nesc_orb = 32.0 "TAI - UTC leap seconds at 2007-11-20 [s]";
  constant Real dut1_nesc_orb = -0.469 "UT1 - UTC at 2007-11-20 [s]";
  constant Real rho_fixed_orb6a = 1.4e-12 "Fixed density for Orbit 6A [kg/m^3]";

  // Standard gravity used by NESC SIM 04/05 propulsion (twostage_prop.dml truncates to 9.8066)
  constant Real g0_prop = 9.80665 "Propulsion Isp gravity constant [m/s^2]";

  // U.S. Standard Atmosphere 1976 constants
  constant Real r0_us76 = 6356766.0 "Effective Earth radius for geopotential altitude [m]";
  constant Real g0_us76 = 9.80665 "Standard gravity for US76 [m/s^2]";
  constant Real R_air = 8314.32 / 28.9644 "Specific gas constant for dry air [J/(kg*K)]";
  constant Real gamma_air = 1.4 "Ratio of specific heats";
  constant Real atmos_cutoff_m = 86000.0 "NESC density cutoff altitude [m]";

  // Exact SI <-> US customary conversion factors
  constant Real ft2m = 0.3048;
  constant Real lbf2N = 4.4482216152605;
  constant Real slug2kg = lbf2N / ft2m;
end Constants;
