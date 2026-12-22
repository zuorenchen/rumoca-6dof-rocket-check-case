# Validation & Benchmark Report — Rumoca 6-DoF Rocket Simulator

All results below were measured from the compiled Rumoca 0.11.1 `c-ode` and `jax-ode` backends after applying the Chapter 3 refinements (`g0_prop = 9.80665 m/s²`, physical staging CM handoff `Δx_CM = 4.623662 m`, 86 km telemetry zeroing, and 6 scalarized control wrench inputs).

---

## 1. Structural Verification & Multi-Target Codegen

| Plant Model | Continuous States | Algebraic Loops | Inputs (`N_U`) | Targets Verified |
|---|---:|---:|---:|---|
| `RocketSim.Plant.RocketPlant6DOF` | **14** (`r_eci[3], v_eci[3], q_ib[4], omega_b[3], m`) | 0 | 9 (scalar) | `c-ode`, `casadi-ode`, `jax-ode`, `rust-fixed-ode` |
| `RocketSim.Plant.PassiveSphere6DOF` | **13** (`r_eci[3], v_eci[3], q_ib[4], omega_b[3]`) | 0 | 0 | `c-ode`, `casadi-ode`, `jax-ode`, `rust-fixed-ode` |
| `RocketSim.Plant.PassiveBrick6DOF` | **13** (`r_eci[3], v_eci[3], q_ib[4], omega_b[3]`) | 0 | 0 | `c-ode`, `casadi-ode`, `jax-ode`, `rust-fixed-ode` |

All three plants compile with `balanced=true`, `matched=true`, `n_algebraic_loops=0`, zero residual equations, and zero internal events.

---

## 2. Passive Stepping-Stone Validation (`t = 30 s`, 3D Position Difference [ft] & Runtime)

| Case | SIM 01 | SIM 02 | SIM 03 | SIM 04 | SIM 05 | SIM 06 | Py DOP853 Solve | Total (+CSV) | RTF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Atmos 01** (Dropped sphere, dragless) | 0.001 | 0.020 | 0.004 | **0.000** | 0.000 | 0.000 | **6.2 ms** | 304.8 ms | **4,843×** |
| **Atmos 02** (Tumbling brick, no damping) | 0.001 | 0.020 | — | **0.000** | 0.000 | 0.000 | **113.0 ms** | 407.7 ms | **266×** |
| **Atmos 06** (Dropped sphere, `CD = 0.1`, WGS-84) | 0.279 | 0.134 | 0.617 | **0.000** | 0.001 | 0.011 | **9.1 ms** | 325.0 ms | **3,311×** |
| **Atmos 09** (Eastward cannonball) | 6.136 | 2.240 | 6.532 | **0.006** | 0.023 | 0.467 | **11.9 ms** | 342.3 ms | **2,530×** |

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
| **Rumoca (Py DOP853) vs SIM 04** | **0.005** | **0.039** | **6.452** | **8.087** | **8.0866** | **565.4 ms** *(2707.5 ms +CSV)* | **354×** |
| **Rumoca (C99 RK4, `dt=2 ms`) vs SIM 04** | **0.005** | **0.039** | **7.198** | **9.019** | **9.0194** | **343.1 ms** *(no I/O)* | **583×** |
| NESC SIM 05 (1 kHz) vs SIM 04 | 0.023 | 5.797 | 19.107 | 21.862 | 21.8024 | — | — |
| Rumoca (Py) vs Rumoca (C99) | — | — | — | — | 0.9328 | — | — |

*(Refinement history: Initial `g0_prop = 9.8066` without staging CM handoff yielded `40.0805 ft` (Py) / `40.7320 ft` (C99) vs SIM 04; updating `g0_prop = 9.80665` and applying the physical `4.623662 m` staging CM shift reduced the error to `8.0866 ft` (Py) / `9.0194 ft` (C99).)*

### 3.3 Key Column Max `|Error|` vs SIM 04
| Column | Rumoca (Py) | Rumoca (C99) | NESC SIM 05 |
|---|---:|---:|---:|
| `altitudeMsl_ft` | 7.1903 | 8.0175 | 21.809 |
| `longitude_deg` | 9.7480e-06 | 1.0883e-05 | 1.2768e-05 |
| `latitude_deg` | 5.6220e-13 | 4.0563e-13 | 3.7866e-14 |
| `eulerAngle_deg_Pitch` | 1.4054e-03 | 1.5649e-03 | 2.7625e-03 |
| `eulerAngle_deg_Yaw` | 3.2628e-11 | 1.9995e-11 | 8.5265e-14 |
| `eulerAngle_deg_Roll` | 1.6147e-11 | 1.2187e-11 | 5.4847e-14 |
| `bodyAngularRateWrtEi_deg_s_Pitch` | 2.0519e-05 | 2.2815e-05 | 8.2319e-05 |
| `localGravity_ft_s2` | 1.9732e-05 | 2.2002e-05 | 5.9850e-05 |
| `ambientTemperature_dgR` | 1.2142e-01 | 1.2142e-01 | 1.2304e-01 |
| `airDensity_slug_ft3` | 2.0557e-09 | 2.0557e-09 | 7.1754e-09 |
| `speedOfSound_ft_s` | 4.9670 | 4.9670 | 4.9682 |
| `aero_bodyForce_lbf_X` | 1.2330e-01 | 1.2328e-01 | 5.0103e-01 |
| `aero_bodyForce_lbf_Z` | 3.6436e-01 | 3.6444e-01 | 2.2349 |
| `aero_bodyMoment_ftlbf_M` | 5.8118 | 5.8131 | 41.443 |
| `dynamicPressure_lbf_ft2` | 7.3997e-03 | 7.3988e-03 | 2.8825e-02 |
| `mach` | 5.0143e-02 | 5.0143e-02 | 5.0220e-02 |

---

## 4. Realtime (HIL) & Batched ML/RL Benchmarks

| Workload | Runtime / Latency | Throughput / Realtime Factor |
|---|---|---|
| Pure C99 single RHS call (`-O3`, 14-state) | **807.1 ns / call** | ~1.24M RHS evals/s (single CPU core) |
| Pure C99 full 200 s Case 17 (`dt = 2 ms`, RK4, 200 runs, no I/O) | **323.23 ms / flight** | **619× realtime** |
| JAX `vmap + jit` CPU rollout (`batch = 1024`, `steps = 200`, `dt = 10 ms`) | **1494.63 ms** | **1.370 × 10⁵ env-steps/s (1,370.2× realtime)** |

---

## 5. Plots
- [case17_overview.png](plots/case17_overview.png)
- [case17_residuals_vs_sim04.png](plots/case17_residuals_vs_sim04.png)
- [passive_cases_validation.png](plots/passive_cases_validation.png)
