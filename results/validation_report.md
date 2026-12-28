# Validation & Benchmark Report — Rumoca 6-DoF Rocket & Spacecraft Simulator

All results below were measured from the compiled Rumoca 0.11.1 `c-ode` and `jax-ode` backends across **37 NASA NESC 2015 check-cases** (`Atmos 01–10`, `Atmos 17`, and all 26 orbital scenarios `Orbit 02–11`; F-16 cases `Atmos 11–16` excluded).

---

## 1. Structural Verification & Multi-Target Codegen

All plants share the minimal 13-state `RocketSim.Plant.CoreRigidBody6DOF` base model (full symmetric 3×3 inertia solved via closed-form Cramer's rule in `Quat.solveSymmetric3x3`).

| Plant Model | Continuous States | Algebraic Loops | Inputs (`N_U`) | Targets Verified |
|---|---:|---:|---:|---|
| `RocketSim.Plant.RocketPlant6DOF` | **14** (`r_eci[3], v_eci[3], q_ib[4], omega_b[3], m`) | 0 | 9 (scalar) | `c-ode`, `casadi-ode`, `jax-ode`, `rust-fixed-ode` |
| `RocketSim.Plant.PassiveSphere6DOF` | **13** (`r_eci[3], v_eci[3], q_ib[4], omega_b[3]`) | 0 | 0 | `c-ode`, `casadi-ode`, `jax-ode`, `rust-fixed-ode` |
| `RocketSim.Plant.PassiveBrick6DOF` | **13** (`r_eci[3], v_eci[3], q_ib[4], omega_b[3]`) | 0 | 0 | `c-ode`, `casadi-ode`, `jax-ode`, `rust-fixed-ode` |
| `RocketSim.Plant.OrbitalSpacecraft6DOF` | **13** (`r_eci[3], v_eci[3], q_ib[4], omega_b[3]`) | 0 | 6 (scalar) | `c-ode`, `casadi-ode`, `jax-ode`, `rust-fixed-ode` |

All four plants compile with `balanced=true`, `matched=true`, `n_algebraic_loops=0`, zero residual equations, and zero internal events. CasADi symbolic Jacobians and JAX `jit`/`vmap`/`jacfwd` are verified finite on both `RocketPlant6DOF` and `OrbitalSpacecraft6DOF` (including 8×8 harmonics, Sun/Moon, MET, and gravity-gradient torque enabled).

---

## 2. Passive Atmospheric Validation (`t = 30 s`, 3D Position Diff [ft] & Runtime)

| Case | SIM 01 | SIM 02 | SIM 03 | SIM 04 | SIM 05 | SIM 06 | Max Euler [deg] | Max Rate [deg/s] | Py DOP853 Solve | RTF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Atmos 01** (Dropped sphere, dragless) | 0.001 | 0.020 | 0.004 | **0.000** | 0.000 | 0.000 | 0.0000 | 0.0000 | **5.8 ms** | **5,210×** |
| **Atmos 02** (Tumbling brick, no damping) | 0.001 | 0.020 | — | **0.000** | 0.000 | 0.000 | 0.0000 | 0.0000 | **101.4 ms** | **296×** |
| **Atmos 03** (Tumbling brick, damped) | 0.000 | 0.020 | — | **0.000** | 0.000 | 0.000 | 0.0046 | 0.0003 | **51.2 ms** | **586×** |
| **Atmos 04** (Sphere drop, round, non-rot, `1/r²`) | — | 18.112 | — | **0.000** | 0.001 | 0.011 | 0.0000 | 0.0000 | **135.3 ms** | **222×** |
| **Atmos 05** (Sphere drop, round, rot, `1/r²`) | — | 18.170 | — | **0.000** | 0.001 | 0.011 | 0.0000 | 0.0000 | **131.6 ms** | **228×** |
| **Atmos 06** (Dropped sphere, `CD = 0.1`, WGS-84) | 0.279 | 0.134 | 0.617 | **0.000** | 0.001 | 0.011 | 0.0000 | 0.0000 | **8.5 ms** | **3,546×** |
| **Atmos 07** (Steady wind, `+20 ft/s` E) | 0.280 | 0.134 | 0.618 | **0.000** | 0.001 | 0.011 | 0.0000 | 0.0000 | **9.7 ms** | **3,078×** |
| **Atmos 08** (2D wind shear, `-20 ft/s + 0.003 h`) | 0.288 | 0.147 | 0.616 | **0.000** | 0.001 | 0.011 | 0.0000 | 0.0000 | **9.2 ms** | **3,269×** |
| **Atmos 09** (Eastward cannonball) | 6.136 | 2.240 | 6.532 | **0.006** | 0.023 | 0.467 | 0.0000 | 0.0000 | **9.6 ms** | **3,112×** |
| **Atmos 10** (Northward cannonball / Coriolis) | 6.130 | 152.606 | 6.521 | **0.006** | 0.023 | 0.469 | 0.0000 | 0.0000 | **10.0 ms** | **2,995×** |

---

## 3. NESC Atmospheric Case 17 — Event Timing & Trajectory Comparison

### 3.1 Discrete Event Timing (Zero-Delay Root Finding)
| Event | Vector-Projected SIM 04 [s] | Rumoca Python DOP853 [s] | Rumoca C99 RK4 [s] |
|---|---:|---:|---:|
| Stage 1 Burnout (`t_bo1`) | 37.380642 | 37.380642353 | 37.380642353 |
| Stage Separation / S2 Ignition (`t_stage`) | 134.170644 | 134.170642353 | 134.170642353 |
| Stage 2 Burnout (`t_bo2`) | 195.364140 | 195.364138353 | 195.364138353 |

### 3.2 Final & Phase-Wise 3D ECI Position Difference vs SIM 04 [ft] & Runtime
Target: within the NESC SIM 04–SIM 05 spread (**≤ 22 ft** at `t = 200 s`).

| Comparison | `S1_burn [0, 37.38 s]` | `Coast [37.38, 134.17 s]` | `S2_burn [134.17, 195.36 s]` | `Orbit [195.36, 200 s]` | Final (`t = 200 s`) | Solve Time | RTF |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Rumoca (Py DOP853) vs SIM 04** | **0.005** | **0.039** | **6.459** | **8.095** | **8.0950** | **532.3 ms** | **376×** |
| **Rumoca (C99 RK4, `dt=2 ms`) vs SIM 04** | **0.005** | **0.039** | **7.198** | **9.019** | **9.0194** | **319.4 ms** *(no I/O)* | **626×** |
| NESC SIM 05 (1 kHz) vs SIM 04 | 0.023 | 5.797 | 19.107 | 21.862 | 21.8024 | — | — |
| Rumoca (Py) vs Rumoca (C99) | — | — | — | — | 0.9245 | — | — |

### 3.3 Key Column Max `|Error|` vs SIM 04
| Column | Rumoca (Py) | Rumoca (C99) | NESC SIM 05 |
|---|---:|---:|---:|
| `altitudeMsl_ft` | 7.1983 | 8.0175 | 21.809 |
| `longitude_deg` | 9.7552e-06 | 1.0883e-05 | 1.2768e-05 |
| `latitude_deg` | 1.2250e-13 | 4.8277e-13 | 3.7866e-14 |
| `eulerAngle_deg_Pitch` | 1.4067e-03 | 1.5649e-03 | 2.7625e-03 |
| `eulerAngle_deg_Yaw` | 2.3306e-11 | 2.9999e-11 | 8.5265e-14 |
| `eulerAngle_deg_Roll` | 1.5756e-11 | 1.4754e-11 | 5.4847e-14 |
| `bodyAngularRateWrtEi_deg_s_Pitch` | 2.0538e-05 | 2.2815e-05 | 8.2319e-05 |
| `localGravity_ft_s2` | 1.9753e-05 | 2.2002e-05 | 5.9850e-05 |
| `ambientTemperature_dgR` | 1.2142e-01 | 1.2142e-01 | 1.2304e-01 |
| `airDensity_slug_ft3` | 2.0557e-09 | 2.0557e-09 | 7.1754e-09 |
| `speedOfSound_ft_s` | 4.9670 | 4.9670 | 4.9682 |
| `aero_bodyForce_lbf_X` | 1.2332e-01 | 1.2328e-01 | 5.0103e-01 |
| `aero_bodyForce_lbf_Z` | 3.6437e-01 | 3.6444e-01 | 2.2349 |
| `aero_bodyMoment_ftlbf_M` | 5.8120 | 5.8131 | 41.443 |
| `dynamicPressure_lbf_ft2` | 7.4018e-03 | 7.3988e-03 | 2.8825e-02 |
| `mach` | 5.0143e-02 | 5.0143e-02 | 5.0220e-02 |

---

## 4. Orbital Check-Cases (All 26 Scenarios, `t = 28,800 s`, vs NESC SIM B)

Simulated with the single 13-state `OrbitalSpacecraft6DOF` plant using `DOP853` (`rtol=atol=1e-12`, `qnorm_gain=0.0`, 3 exact continuous segments for pulses `06C`, `06D`, `09A–D`). Note `Orbit_06A` shows `68.09%` density telemetry diff because `SIM B` outputs dynamic MET density while applying fixed `ρ = 1.4×10⁻¹² kg/m³` for drag; `Orbit_06C` (`0.090 m` vs `SIM B`) and `Orbit_06D` (`1.469 m` vs `SIM B`) match `SIM C` to **`0.0005 m`** and **`0.0001 m`**, respectively (the diff vs `SIM B` is `SIM B`'s fixed-step integration across pulse edges); `Orbit_05b_sim_A.csv` is corrupted in NASA's archive and automatically skipped.

| Case | Final ECI [m] | Max ECEF [m] | Max LVLH Euler [deg] | Max Rate [deg/s] | Med ρ Err [%] | Py DOP853 Solve | RTF |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Orbit_02** (2-body propagation, ISS) | **0.001** | **0.010** | 0.0000 | 0.00000 | **0.00%** | **125.1 ms** | **230,181×** |
| **Orbit_03A** (4×4 GEM-T1 gravity, ISS) | **0.001** | **0.010** | 0.0000 | 0.00000 | **0.00%** | **123.3 ms** | **233,661×** |
| **Orbit_03B** (8×8 GEM-T1 gravity, ISS) | **0.001** | **0.010** | 0.0000 | 0.00000 | **0.00%** | **129.8 ms** | **221,797×** |
| **Orbit_04** (Sun/Moon 3rd-body, ISS) | **0.005** | **0.016** | 0.0000 | 0.00000 | **0.00%** | **122.0 ms** | **236,076×** |
| **Orbit_05A** (MET, min solar `F10.7=70, Ap=0`) | **0.001** | **0.010** | 0.0000 | 0.00000 | **0.01%** | **121.8 ms** | **236,506×** |
| **Orbit_05B** (MET, mean solar `F10.7=128.8, Ap=15.7`) | **0.001** | **0.010** | 0.0000 | 0.00000 | **0.00%** | **120.3 ms** | **239,334×** |
| **Orbit_05C** (MET, max solar `F10.7=250, Ap=25`) | **0.001** | **0.010** | 0.0000 | 0.00000 | **0.00%** | **121.4 ms** | **237,230×** |
| **Orbit_06A** (Sphere drag, fixed `ρ = 1.4e-12`) | **0.001** | **0.010** | 0.0000 | 0.00000 | *(fixed ρ)* | **117.6 ms** | **244,797×** |
| **Orbit_06B** (Sphere drag, dynamic MET) | **1.059** | **1.064** | 0.0000 | 0.00000 | **0.00%** | **122.0 ms** | **236,023×** |
| **Orbit_06C** (Plane-change pulse, `-29 kN Y`) | **0.090** | 0.220 | 0.0001 | 0.00000 | 1.56% | **112.3 ms** | **256,530×** |
| **Orbit_06D** (Escape pulse to `105,600 km`, `+66.4 kN X`) | **1.469** | **1.548** | 0.0000 | 0.00000 | **0.01%** | **58.2 ms** | **494,479×** |
| **Orbit_07A** (Ellip, 4×4 + 3rd-body) | **0.004** | **0.017** | 0.0000 | 0.00000 | **0.00%** | **124.6 ms** | **231,052×** |
| **Orbit_07B** (Ellip, 8×8 + 3rd-body) | **0.004** | **0.017** | 0.0000 | 0.00000 | **0.00%** | **126.0 ms** | **228,522×** |
| **Orbit_07C** (Ellip, 4×4 + 3rd-body + MET drag) | **0.924** | **0.929** | 0.0000 | 0.00000 | **0.00%** | **125.0 ms** | **230,363×** |
| **Orbit_07D** (Ellip, 8×8 + 3rd-body + MET drag) | **0.923** | **0.928** | 0.0000 | 0.00000 | **0.00%** | **126.6 ms** | **227,562×** |
| **Orbit_08A** (ISS torque-free, zero inertial rate) | **0.001** | **0.010** | 0.0000 | 0.00000 | — | **122.6 ms** | **234,849×** |
| **Orbit_08B** (ISS torque-free, zero LVLH rate) | **0.001** | **0.010** | 0.0000 | 0.00000 | — | **118.5 ms** | **243,103×** |
| **Orbit_09A** (ISS `+10 N·m X` torque, zero inertial) | **0.000** | **0.010** | 0.0000 | 0.00000 | — | **129.2 ms** | **222,993×** |
| **Orbit_09B** (ISS `+10 N·m X` torque, zero LVLH) | **0.000** | **0.010** | 0.0000 | 0.00000 | — | **123.0 ms** | **234,101×** |
| **Orbit_09C** (ISS `+10 N, +10 N·m X`, zero inertial) | **0.001** | **0.010** | 0.0000 | 0.00000 | — | **123.5 ms** | **233,186×** |
| **Orbit_09D** (ISS `+10 N, +10 N·m X`, zero LVLH) | **0.000** | **0.010** | 0.0000 | 0.00000 | — | **129.1 ms** | **223,042×** |
| **Orbit_10A** (GG cylinder, circ, zero LVLH rate) | **0.001** | **0.010** | 0.0000 | 0.00000 | **0.00%** | **134.2 ms** | **214,613×** |
| **Orbit_10B** (GG cylinder, circ, `+0.01°/s` pitch) | **0.001** | **0.010** | 0.0000 | 0.00000 | **0.00%** | **131.5 ms** | **219,073×** |
| **Orbit_10C** (GG cylinder, ellip, zero LVLH rate) | **0.001** | **0.010** | 0.0000 | 0.00000 | **0.00%** | **129.5 ms** | **222,352×** |
| **Orbit_10D** (GG cylinder, ellip, `+0.01°/s` pitch) | **0.001** | **0.010** | 0.0000 | 0.00000 | **0.00%** | **128.5 ms** | **224,201×** |
| **Orbit_11** (Full ISS: 8×8 + 3B + MET drag + GG) | **0.326** | **0.331** | **0.0106** | **0.00000** | **0.00%** | **149.6 ms** | **192,553×** |

### 4.1 NASA Vol. II / Dataset Errata Identified & Verified Against CSVs
- **Ellipsoid flattening (Table 73):** Orbital reference uses `1/f = 298.3` (not WGS-84 `298.257223563`, which differs by `1.775 m` altitude).
- **Gravity-gradient off-diagonal signs (Vol. II Eq. 36):** Printed off-diagonal `Ixy, Ixz, Iyz` signs are inverted; first-principles `τ = (3μ/r⁵)(r_b × I r_b)` with `I` from Eq. 3 (`[[Ixx, -Ixy, -Izx], [-Ixy, Iyy, -Iyz], [-Izx, -Iyz, Izz]]`) matches `Orbit_11_sim_B.csv`.
- **Atmos 03 altitude (Table 27):** Table prints `0 ft`; all reference CSVs begin at `30,000 ft`.
- **Atmos 04/05 initial spin rates:** All four NASA reference sims (`02, 04, 05, 06`) initialize inertial body rate at `(10, 20, 30) deg/s`.
- **Orbit 05B orbit (Excel J8–J10):** Spreadsheet lists circular orbit; Vol. II Table 52 and `Orbit_05b_sim_B.csv` use the elliptical orbit `[-4315967.74, 960356.20, 5167269.53] m`.
- **Orbit 05B corrupted archive:** `Orbit_05b_sim_A.csv` contains invalid near-zero altitudes and negative densities; skipped automatically in `compare.py`.
- **Orbit 10A–D attitude & rate (Tables 68–71):** Initial attitude is intrinsic **2-3-1** `Ry(85°) @ Rz(1°)` (yielding 3-2-1 `[11.2814, 84.9012, 11.325] deg`). `10A/10C` start at exact `zero_lvlh` rate; `10B/10D` add `+0.01 deg/s` pitch rate wrt LVLH (Tables 69/71 repeat `-0.065 deg/s`).

See [docs/nesc_errata.md](../docs/nesc_errata.md) for the complete 16-item catalog of all Atmospheric and Orbital NESC mistakes, mismatches, and archive defects.

---

## 5. Realtime (HIL) & Batched ML/RL Benchmarks

| Workload | Runtime / Latency | Throughput / Realtime Factor |
|---|---|---|
| Pure C99 single RHS call (`-O3`, 14-state rocket) | **767.0 ns / call** | ~1.30M RHS evals/s (single CPU core) |
| Pure C99 full 200 s Case 17 (`dt = 2 ms`, RK4, 50 runs, no I/O) | **319.35 ms / flight** | **626× realtime** |
| JAX `vmap + jit` CPU rollout (`batch = 1024`, `steps = 200`, `dt = 10 ms`) | **1494.63 ms** | **1.370 × 10⁵ env-steps/s (1,370.2× realtime)** |

---

## 6. Plots
- [case17_overview.png](plots/case17_overview.png)
- [case17_residuals_vs_sim04.png](plots/case17_residuals_vs_sim04.png)
- [passive_cases_validation.png](plots/passive_cases_validation.png)
- [orbital_cases_validation.png](plots/orbital_cases_validation.png)
- [ascent_to_orbit.png](plots/ascent_to_orbit.png) — 8 h two-stage rocket launch-to-orbit verification (`RocketPlant6DOF`, `54.0°` / `160 s` coast → `148.5 × 6,009 km` sustained orbit, `3.20` revolutions, `6.45e-13` rel J2 energy drift)
- SimuPy-Flight-style per-case comparison plots (`results/plots/simupy_style/`, 422 plots, gitignored): generated locally via `make simupy-plots` and published as CI artifacts (`rumoca-6dof-artifacts`).
