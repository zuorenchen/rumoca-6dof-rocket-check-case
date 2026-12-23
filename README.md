# Rumoca 6-DoF Rocket Simulator — NESC Check-Case Validation

[![6-DoF CI Pipeline](https://github.com/zuorenchen/rumoca-6dof-rocket-check-case/actions/workflows/ci.yml/badge.svg)](https://github.com/zuorenchen/rumoca-6dof-rocket-check-case/actions/workflows/ci.yml)

Minimal-state 6-DoF rocket simulator written in Modelica for [Rumoca](https://rumoca.cognipilot.org/) (`0.11.1`), paired with an external zero-delay staging controller in C99 and Python, validated against the [NASA NESC 2015 Six-Degree-of-Freedom Flight Simulation Check-cases](https://nescacademy.nasa.gov/flightsim/2015) — primarily **Atmospheric Check-case 17 (Unguided Two-Stage Rocket Launch)** plus passive stepping-stone **Cases 1, 2, 6, and 9**.

- **Case 17 accuracy:** **8.09 ft** (Python DOP853) / **9.02 ft** (native C99 RK4, `dt = 2 ms`) 3D ECI position error vs NASA SIM 04 at `t = 200 s` — tighter than NASA's own SIM 05 (`21.80 ft` vs SIM 04).
- **Realtime HIL (C99):** `807.1 ns` per RHS call, `323.2 ms` per 200 s flight (**619× realtime** at `dt = 2 ms`).
- **ML/RL throughput (JAX CPU `vmap + jit`):** **1.370 × 10⁵ env-steps/s** (**1,370.2× realtime** at `batch = 1024`).
- **Differentiable / EKF / NMPC ready:** Exact 14-state explicit ODE with zero algebraic loops, verified on `c-ode`, `casadi-ode` (both exact tables and C∞ smooth aero surrogate), `jax-ode`, and `rust-fixed-ode`.

---

## Architecture & Module Layout

```text
modelica/RocketSim/
  Constants.mo                    WGS-84, J2, US76, propulsion, and unit constants
  Math/Quat.mo                    Scalar-first quaternion DCM, rotation, Baumgarte kinematics, Euler 3-2-1
  Environment/
    GravityJ2.mo                  Closed-form ECI J2 gravitation (NASA Vol. II Eqs. 29-31)
    Geodesy.mo                    ECI↔ECEF, 2-pass closed-form Bowring ECEF→LLA, NED DCM
    USStandardAtmosphere1976.mo   7-layer analytic US76 + NESC 86 km cutoff & AD-safe Mach helper
  Vehicle/
    Propulsion.mo                 Constant-thrust S1/S2 propulsion (twostage_prop.dml)
    MassProperties.mo             Linear stage-wise mass, inertia, J̇, and CM shift (twostage_inertia.dml)
    Aero.mo                       1-D clamped lookup tables (twostage_aero.dml) + smooth surrogate mode
  Plant/
    RigidBodyBase6DOF.mo          Shared partial 13-state rigid-body 6-DoF EOM & environment base
    PassiveBodyBase6DOF.mo        Shared partial constant-mass isotropic-drag base
    RocketPlant6DOF.mo            14-state variable-mass rocket plant extending RigidBodyBase6DOF
    PassiveSphere6DOF.mo          13-state passive sphere extending PassiveBodyBase6DOF (Cases 1, 6, 9)
    PassiveBrick6DOF.mo           13-state passive asymmetric brick extending PassiveBodyBase6DOF (Case 2)
controller/
  staging_controller.{h,c}        External zero-delay staging state machine + CM handoff + wrench hook
sim/
  run_case17.c                    Standalone C99 runner (RK4 + bisection root landing + benchmark)
python/
  fetch_reference.py              Downloads & extracts official NESC .dml models and reference CSVs
  build_plants.py                 Compiles .mo plants via Rumoca into C99, CasADi, JAX, and .so libs
  ic_builder.py                   Converts NESC geodetic/NED/Euler/ECEF-rate ICs to ECI SI state
  c_plant_wrapper.py              ctypes wrapper with dynamic y_slot/p_slot lookup
  controller.py                   Python mirror of external zero-delay staging controller + CM handoff
  run_sim.py                      Runs Cases 1, 2, 6, 9, and 17 via DOP853 with exact event detection
  compare.py                      Computes residuals vs NESC datasets and generates validation plots
  benchmark.py                    C99 HIL latency/RTF and JAX vmap+jit throughput benchmarks
docs/chapter1_study.md            NESC assumptions, jet-damping proof, discrepancy fixes, MultiBody trade-off
results/validation_report.md      Full quantitative validation and benchmark tables
results/plots/                    Generated overlay and residual figures
tests/                            Unit, codegen/AD, and end-to-end NESC validation pytest suite
```

### Minimal States (No `Modelica.Mechanics.MultiBody` Overhead)
| State | Dim | `RocketPlant6DOF` | Passive Plants | Notes |
|---|---:|:---:|:---:|---|
| `r_eci` | 3 | Yes | Yes | ECI position `[m]` |
| `v_eci` | 3 | Yes | Yes | ECI velocity `[m/s]` |
| `q_ib` | 4 | Yes | Yes | Body→ECI unit quaternion `[w, x, y, z]`, Baumgarte norm stabilized |
| `omega_b` | 3 | Yes | Yes | Body angular rate wrt ECI `[rad/s]` |
| `m` | 1 | Yes | — | Active total vehicle mass `[kg]` (`314→134 t`, jump `99 t`, `99→19 t`) |
| **Total** | | **14** | **13** | Index-0 explicit ODE, 0 algebraic loops |

Control inputs to `RocketPlant6DOF` (`N_U = 9` scalarized for CasADi/JAX AD): `stage1_cmd`, `stage2_cmd`, `staged_cmd`, `F_ctrl_bx`, `F_ctrl_by`, `F_ctrl_bz`, `M_ctrl_bx`, `M_ctrl_by`, `M_ctrl_bz`.

See [docs/chapter1_study.md](docs/chapter1_study.md) for why explicit quaternion EOMs are used instead of `Modelica.Mechanics.MultiBody` in Rumoca 0.11.1, and for the analytical proof of jet damping (`k_jet = 0.5`).

---

## Quick Start

```bash
# 1. Install Python dependencies (rumoca 0.11.x + gcc/make required)
pip install -r requirements.txt

# 2. Run the full local pipeline end-to-end:
#    fetch -> build plants & C99 runner -> simulate -> validate/plot -> pytest -> benchmark
make pipeline
```

Individual `Makefile` targets are also available: `make fetch`, `make all`, `make sim`, `make validate`, `make test`, `make benchmark`, `make secret-check`, and `make clean`.

### Automated CI Pipelines (GitHub Actions)
- **[`.github/workflows/ci.yml`](.github/workflows/ci.yml):** Runs on pushes and PRs to `main` (and manual dispatch). Executes secret/path hygiene scanning, caches NASA NESC 2015 reference data, compiles Modelica plants to C99/CasADi/JAX, runs C99 and Python check-cases, posts validation & benchmark tables to the job summary, enforces `pytest` gates (JUnit XML), and uploads plots and generated code as artifacts (`retention-days: 14`).
- **[`.github/workflows/rumoca-compat.yml`](.github/workflows/rumoca-compat.yml):** Runs weekly (Mondays 06:00 UTC) and on manual dispatch against the latest PyPI `rumoca` release to catch upstream compiler regressions early.

---

## Validation Summary

| Case | Reference | Final 3D Pos Error (`t_end`) |
|---|---|---:|
| Atmos 01 (Dropped sphere, dragless) | NESC SIM 04 | **0.000 ft** |
| Atmos 02 (Tumbling brick, no damping) | NESC SIM 04 | **0.000 ft** |
| Atmos 06 (Dropped sphere, `CD = 0.1`) | NESC SIM 04 | **0.000 ft** |
| Atmos 09 (Eastward cannonball) | NESC SIM 04 | **0.006 ft** |
| **Atmos 17** (Two-stage rocket, Python DOP853) | NESC SIM 04 | **8.087 ft** |
| **Atmos 17** (Two-stage rocket, C99 RK4 `dt=2 ms`) | NESC SIM 04 | **9.019 ft** |
| *Reference spread:* NESC SIM 05 (1 kHz) | NESC SIM 04 | *21.802 ft* |

Full column-by-column tables, phase breakdowns, and benchmarks are in [results/validation_report.md](results/validation_report.md).
