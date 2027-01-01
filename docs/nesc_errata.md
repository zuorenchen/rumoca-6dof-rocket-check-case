# NASA NESC 2015 Check-Case Errata & Mismatches

This catalog consolidates every documentation mistake, parameter mismatch, ambiguity, and archive defect discovered while validating 37 NASA NESC 2015 Six-Degree-of-Freedom Flight Simulation Check-cases (`Atmos 01–10`, `Atmos 17`, and all 26 orbital scenarios `Orbit 02–11`; F-16 cases `Atmos 11–16` excluded) across NASA/TM-2015-218675 Vol. II, DAVE-ML files, `README.html`, `Initial_Conditions.xlsx`, the NESC website, and the reference CSV archives (`SIM 04` for Atmospheric, `SIM B` for Orbital).

---

## Master Errata & Mismatches Table (16 Items)

| # | Scope / Case(s) | Source with Mistake / Ambiguity | Printed / Archived Discrepancy | Verified Ground Truth (CSV / DML) | Impact & Repo Handling |
|---:|---|---|---|---|---|
| 1 | **Atmos 02** | Vol. II Table 26 | Prints initial altitude `0 ft`. | Prose §C.1.2 and all `Atmos_02_sim_*.csv` start at **`30,000 ft`**. | Handled in `sim/py/run_nesc.py` (**0.000 ft** vs SIM 04). |
| 2 | **Atmos 03** | Vol. II Table 27 | Prints initial altitude `0 ft`. | All `Atmos_03_sim_*.csv` start at **`30,000 ft`**. | Handled in `sim/py/run_nesc.py` (**0.000 ft** vs SIM 04). |
| 3 | **Atmos 03** | `brick_aero.dml` | Rounds brick reference geometry to 5 digits: `S = 0.22222 ft²`, `b = 0.33333 ft`, `cbar = 0.66667 ft`. | `SIM 04` uses exact rational fractions **`2/9`**, **`1/3`**, **`2/3`**. | `~3e-5` relative moment diff (`0.0046 deg` Euler diff at `30 s`); documented in `PassiveBrick6DOF.mo` and the [validation report](https://zuorenchen.github.io/rumoca-6dof-rocket-check-case/). |
| 4 | **Atmos 04 & 05** | Vol. II Tables 28–29 | Omit / leave zero initial angular rates. | All four NASA reference sims (`SIM 02, 04, 05, 06`) initialize body angular rate at **`(10, 20, 30) deg/s`**. | Handled in `sim/py/run_nesc.py` (**0.000 ft**, **0.0000 deg** vs SIM 04). |
| 5 | **Atmos 01–10 & 17** | Vol. II prose | Ambiguously states body rates "wrt local frame" / "body axes". | Verified across all atmospheric CSVs to mean body-axis rates **wrt the Earth-fixed frame** (no transport rate): `ω_b,i = ω_b,ic + C_ib^T [0, 0, ω_e]`. | Implemented in `sim/py/ic_builder.py` (`build_eci_ic`). |
| 6 | **Atmos 17** | NESC website summary table | Prints `Izz = Ixx`. | Official `twostage_inertia.dml` and CSVs use axisymmetric **`Izz = Iyy`**. | Implemented in `RocketModel/Vehicle/MassProperties.mo`. |
| 7 | **Atmos 17** | `README.html` | Gives initial speed `0.1 ft/s` along body `+x`. | Vol. II IC table and `SIM 04/05/06` use **`v_NED = [0, 0, -0.32808399] ft/s`** (`0.1 m/s` vertically upward). | Implemented in `sim/py/run_nesc.py` and `sim/c/run_case17.c`. |
| 8 | **Atmos 17** | `twostage_prop.dml` | Writes truncated `g0 = 9.8066 m/s²`. | `SIM 04/05` burnout/staging times (`37.380642 s`, `134.170644 s`, `195.364140 s`) match standard **`9.80665 m/s²`** to `~2 µs`. | Implemented in `RocketModel/Constants.mo` and `Vehicle/Propulsion.mo`. |
| 9 | **Atmos 17** | Vol. II prose | Omits explicit staging CM kinematic handoff equations. | Jettisoning empty Stage 1 shifts the tracked CM forward by **`Δx_CM = 4.623662 m` (`15.169495 ft`)** (`9.421642 → 4.797980 m` aft of nose); `SIM 04/05` apply instantaneous `r += C_ib Δr_b`, `v += C_ib (ω_b × Δr_b)` at `t_stage`. | Implemented in `controller/staging_controller.c` and `controller/staging.py`. |
| 10 | **Atmos 17** | Vol. II prose / telemetry definitions | Does not specify full above-`86 km` telemetry zeroing or exact `localGravity_ft_s2` convention. | Above `86 km`, `SIM 04` zeros not only `ρ`, but also `T`, `P`, `a`, and `Mach`; `localGravity_ft_s2` logs **pure gravitation** (excluding centrifugal relief). | Implemented in `RocketModel/Environment/USStandardAtmosphere1976.mo` and `validation/nesc/metrics.py`. |
| 11 | **Orbital (All `Orbit 02–11`)** | Vol. II Table 73 vs WGS-84 | Uses GEM-T1/DSES flattening rather than standard WGS-84 (unflagged if assuming WGS-84 everywhere). | Orbital reference uses **`1/f = 298.3`** (WGS-84 `298.257223563` introduces a `1.775 m` MSL altitude error on `Orbit_02_sim_B.csv`). | Parameterized in `RocketModel/Constants.mo` and `Environment/Geodesy.mo`. |
| 12 | **Orbit 05B** | `Initial_Conditions.xlsx` (`J8–J15`) | Lists the circular orbit `[-4292653.41, ...]`. | Vol. II Table 52 and `Orbit_05b_sim_B.csv` use the **highly elliptical** orbit **`[-4315967.74, 960356.20, 5167269.53] m`**. | Handled in `sim/py/run_nesc.py` (**0.001 m** ECI match vs SIM B). |
| 13 | **Orbit 05B** | `Orbit_05b_sim_A.csv` archive | Reference CSV is corrupted with near-zero altitudes and negative air densities (`ρ < 0`). | Unusable archive file; `SIM B` is valid. | Automatically filtered in `validation/nesc/metrics.py`. |
| 14 | **Orbit 06A** | `Orbit_06a_sim_B.csv` | Logs dynamic MET density in the `airDensity_kg_m3` telemetry column despite fixed-density spec. | Drag EOM actually applies fixed **`ρ = 1.4e-12 kg/m³`** (matches our trajectory to **0.001 m** over 8 h). | Handled and annotated in `validation/nesc/metrics.py` and the [validation report](https://zuorenchen.github.io/rumoca-6dof-rocket-check-case/). |
| 15 | **Orbit 10A–D** | Vol. II Tables 68–71 | Label initial LVLH attitude as `3-2-1 [0, 85, 1] deg`; print rounded `-0.065 deg/s` and copy-paste it into `10B/10D` without the prose's `+0.01 deg/s` pitch rate. | Reference sims apply intrinsic **2-3-1** `Ry(85°) @ Rz(1°)` (yielding 3-2-1 `[11.2814, 84.9012, 11.325] deg`), with exact `zero_lvlh = C_lb^T [0, -|h|/|r|², 0]` for `10A/10C` and `zero_lvlh + [0, +0.01°, 0]` for `10B/10D`. | Handled in `sim/py/ic_builder.py` and `sim/py/run_nesc.py` (**0.001 m**, **0.0000 deg** vs SIM B). |
| 16 | **Orbit 11 (Full ISS)** | Vol. II Eq. 36 vs Eq. 3 | Prints **inverted signs** on the off-diagonal `Ixy, Ixz, Iyz` product-of-inertia terms in the gravity-gradient torque equation (`2.4×` error on ISS if used literally). | First-principles `τ_gg = (3μ/r⁵)(r_b × I r_b)` with Eq. 3's inertia tensor `I = [[Ixx, -Ixy, -Izx], [-Ixy, Iyy, -Iyz], [-Izx, -Iyz, Izz]]` matches `Orbit_11_sim_B.csv`. | Implemented in `RocketModel/Environment/GravityHarmonics.mo`. |

---

## Notable Cross-Simulator Outliers in NASA Reference Archives

These are simulator-specific discrepancies observed inside NASA's archived CSVs (not specification errors in our reference choice):

| Simulator | Case(s) | Observed Discrepancy | Root Cause / Reference Note |
|---|---|---|---|
| `SIM 02` | `Atmos 04`, `Atmos 05` | `~18.1 ft` final position offset vs `SIM 04` | Reference simulator modeling difference vs `SIM 04/05/06`. |
| `SIM 02` | `Atmos 10` | `152.6 ft` final position offset (northward Coriolis) | Reference simulator Coriolis/frame handling discrepancy. |
| `SIM 05` | `Atmos 17` | `21.80 ft` final position drift at `t = 200 s` | `1 kHz` fixed-step staging event detection lag. |
| `SIM 06` | `Atmos 17` | `~61,000 ft` divergence | Nonlinear inertia approximation in `SIM 06`. |
| `SIM C` | `Orbit 10A–D` | LVLH attitude mismatch | Documented LVLH Euler convention bug in Vol. II §D.2.22. |

---

## Related Errata Catalogs

- **NASA NESC 2023 Lunar Check-Cases (`Lunar_01`–`Lunar_09b`):** [docs/lunar_errata.md](lunar_errata.md) (6 items + cross-simulator outliers)
- **NASA HL-20 Reentry Check-Cases (`NASA-TM-107580` + `HL20_aero.dml`):** [docs/hl20_errata.md](hl20_errata.md) (7 items)
