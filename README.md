# Rumoca 6-DoF Rocket Simulator — NESC Check-Case Validation

[![6-DoF CI Pipeline](https://github.com/zuorenchen/rumoca-6dof-rocket-check-case/actions/workflows/ci.yml/badge.svg)](https://github.com/zuorenchen/rumoca-6dof-rocket-check-case/actions/workflows/ci.yml)
[![Validation Report (GitHub Pages)](https://img.shields.io/badge/validation%20report-GitHub%20Pages-blue)](https://zuorenchen.github.io/rumoca-6dof-rocket-check-case/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zuorenchen/rumoca-6dof-rocket-check-case/blob/main/examples/colab_gpu_benchmark.ipynb)

Minimal-state 6-DoF rocket & spacecraft simulator written in Modelica for [Rumoca](https://rumoca.cognipilot.org/) (`0.11.1`), paired with external zero-delay staging control in C99 and Python, validated against **37 NASA NESC 2015 Six-Degree-of-Freedom Flight Simulation Check-cases** (`Atmos 01–10`, `Atmos 17`, and all **26 orbital scenarios `Orbit 02–11`**; F-16 cases excluded) plus **4 real-flight RocketPy ascents**.

- **CI-generated Validation & Benchmarks:** All accuracy tables, SimuPy-Flight-style plots (37 cases), NESC run times, HIL/JAX benchmarks, RocketPy real-flight comparisons, and ascent-to-orbit diagnostics are published automatically on **[GitHub Pages](https://zuorenchen.github.io/rumoca-6dof-rocket-check-case/)**.
- **Atmospheric & Orbital Fidelity:** Shared ECI/WGS-84/J2 rigid-body base models covering spherical Earth, `1/r²`, rotational damping, steady/shear wind, IAU-76/80/82 Earth orientation, GEM-T1 `4×4`/`8×8` harmonics, Sun/Moon 3rd-body ephemeris, Jacchia 1970 / NASA CR-179359 MET thermosphere, and gravity-gradient torque.
- **Realtime HIL & ML/RL Ready:** Native C99 `c-ode` shared libraries and loop-free JAX `vmap + jit` (`float64`) rollouts compiled from the same Modelica source.
- **Differentiable (AD Jacobians):** Exact **CasADi symbolic** (`∂f/∂x`, `∂f/∂u`) and **JAX forward-mode** (`jax.jit(jax.jacfwd(...))`) Jacobians verified finite across `RocketPlant6DOF`, `RigidBody6DOF_Orbital`, `RocketPyPlant6DOF`, and `StrapdownINS`, with zero algebraic loops across `c-ode`, `casadi-ode`, `jax-ode`, and `rust-fixed-ode`.

---

## Validation & Simulation Results

Live tables, runtime metrics, and plots are generated directly from CI simulation outputs and published to:

- **[https://zuorenchen.github.io/rumoca-6dof-rocket-check-case/](https://zuorenchen.github.io/rumoca-6dof-rocket-check-case/)** — All 37 NESC cases (with velocity, position, attitude, rate, density, and runtime metrics), Case 17 event timing & channel errors, all 422 SimuPy-Flight-style comparison plots, C99 HIL / JAX benchmarks, 4 RocketPy real-flight ascents (including Camões GNSS & AirBrakes), 8 h ascent-to-orbit verification (open-loop and closed-loop TVC GNC with MEKF/UKF navigation), and the synthetic TwoStageLV LOX/RP-1 closed-loop ascent to a 400 km orbit (throttle, slosh, flex, notch).
- **[docs/nesc_errata.md](docs/nesc_errata.md)** — Complete 16-item catalog of NASA NESC documentation mistakes, mismatches, and archive defects.

To build the exact same static site locally into `build/site/index.html`, run `make pages` after running the simulation scripts.

---

## Architecture & Module Layout

```text
RocketModel/
  model_hierarchy.md              Mermaid inheritance, composition, and call graph for all .mo modules
  Constants.mo                    WGS-84, spherical Earth, GEM-T1 Table 73 orbital, US76, & unit constants
  Math/Quat.mo                    Quaternion DCM/kinematics, Euler 3-2-1, LVLH DCM, symmetric 3×3 solve
  Environment/
    GravityJ2.mo                  Closed-form ECI J2 & inverse-square 1/r² gravitation
    Geodesy.mo                    ECI↔ECEF (custom spin rate), Bowring ellipsoid (custom 1/f), & spherical LLA
    USStandardAtmosphere1976.mo   7-layer analytic US76 + NESC 86 km cutoff & AD-safe Mach helper
    EarthOrientation.mo           IAU-76 precession, full 106-term IAU-80 nutation, & IAU-82 GMST/GAST
    GravityHarmonics.mo           GEM-T1 4×4/8×8 Cunningham harmonics & gravity-gradient torque
    ThirdBodyEphemeris.mo         Analytic Sun + 16-term ELP-2000 Moon ephemeris & 3rd-body perturbation
    ThermosphereMET.mo            Jacchia 1970 / NASA CR-179359 MET (10-pt GL quadrature, 2500 km cutoff)
  Vehicle/
    Propulsion.mo                 Constant-thrust S1/S2 propulsion (twostage_prop.dml)
    MassProperties.mo             Linear stage-wise mass, inertia, J̇, and CM shift (twostage_inertia.dml)
    Aero.mo                       1-D clamped lookup tables (twostage_aero.dml) + smooth surrogate mode
    Table1D.mo                    AD-safe clamped 1-D uniform-grid lookup tables (32 / 64 / 128 knots)
    BarrowmanAero.mo              Parameterized Mach drag + multi-surface Barrowman lifting/fin aerodynamics
  Generated/                      Codegen'd `VehicleBase/VehicleNESC/VehicleTwoStageLV` parameter packages (from `params/*.toml`)
  Dynamics/
    PropellantSlosh.mo            Toggleable 2-tank, 2-axis slosh pendulums (+8 states)
    FlexBody.mo                   Toggleable 2-mode free-free bending (+8 states, mass-scheduled, IMU/nozzle coupling)
  Hardware/
    ThrottleActuator.mo           Toggleable throttle lag actuator (TwoStageLV)
    TVCActuator.mo                Toggleable 2-state 5 Hz / ±15° TVC nozzle actuator (cone/box clamp + wrench)
    IMUSensor.mo                  Toggleable LN-200S IMU (lever arm, 6 bias drift states, cal matrix, saturation)
    GPSSensor.mo                  Toggleable TR-2S LEO GPS (lever arm, 3 position bias states, noise inputs)
  Navigation/
    StrapdownINS.mo               16-state IMU-origin strapdown INS + GNSS lever-arm observation model
  Plant/
    CoreRigidBody6DOF.mo          Shared 13-state rigid-body EOM with full symmetric 3×3 inertia
    RigidBody6DOF.mo              Hybrid 6-DoF plant with compile-time lean variants (Atmos, Rocket, Orbital, HL20, Lunar)
    EarthAtmosphereBase6DOF.mo    Shared Earth-rotating geodesy, J2/1/r², NED/Euler, airspeed, & qbar base
    RigidBodyBase6DOF.mo          Shared US76 + linear wind-shear base with diagonal inertia
    RocketPlant6DOF.mo            Rocket plant (14-state default; TVC/IMU/GPS → 25-state; TwoStageLV → 42-state)
    RocketPyPlant6DOF.mo          13-state RocketPy ascent plant (tabulated env/wind, full 3×3 inertia, Barrowman)
controller/
  staging_controller.{h,c}        External zero-delay staging state machine + CM handoff + wrench hook
  staging.py                      Python mirror of external zero-delay staging controller + CM handoff
  gnc/                            Python glue, shared specs, AD codegen & ctypes bridge (specs, manifold, ins_backend, gen_c_jac, c_bridge)
  gnc_c/                          Static-allocation C99 flight-computer GNC controller (build/libgnc_controller.so)
sim/
  c/
    dopri5.h                      Generic header-only Dormand-Prince 5(4) FSAL adaptive stepper
    run_case17.c                  Standalone C99 runner (RK4 + bisection root landing + benchmark)
    rocketpy_c_runner.c           Pure-C99 adaptive DOPRI5 ascent & OpenMP Monte Carlo runner
  py/
    build_plants.py               Compiles .mo plants via Rumoca into C99, CasADi, JAX, .so libs & manifest JSON
    plant_wrapper.py              ctypes wrapper with dynamic y_slot/p_slot lookup
    ic_builder.py                 Converts geodetic/NED/LVLH ICs (incl. 2-3-1) to J2000 ECI SI state
    run_nesc.py                   Runs Atmos 01–10, 17, and Orbit 02–11 via DOP853 (exact pulse segments)
validation/
  fetch_reference.py              Downloads & extracts NESC models and all 37 check-case CSV archives
  simupy_plots.py                 Generates SimuPy-Flight-style plots + manifest.json (nesc_testcase_helper.py)
  nesc/                           NESC residual comparison package (metrics, plots, report)
  pages/                          Static GitHub Pages site builder (Validation & Examples sections)
examples/
  benchmark.py                    C99 HIL latency/RTF and JAX vmap+jit benchmarks + JSON metrics
  colab_gpu_benchmark.ipynb       Google Colab GPU benchmark (JAX vmap+jit RK4 rollouts & batched AD Jacobians)
  ascent/                         8 h ascent-to-orbit package (open_loop, closed_loop for `--vehicle nesc|two_stage_lv`, plots, cli)
  rocketpy_bridge/
    _common.py                    Shared WGS-84 constants/projections, timing, CPU metadata, & JSON helpers
    frames.py                     RocketPy 3-1-3/body-frame transforms & fast Bowring vertical velocity
    airbrakes.py                  Pre-sampled 41×41 bilinear AirBrakes drag table
    fetch_examples.py             SHA-256 pinned fetcher for RocketPy real-flight & Calisto MC datasets
    extractor.py                  Extracts SI parameter arrays from rocketpy.Rocket & Environment
    c_runner.py                   ctypes wrapper around build/librocketpy_runner.so (single & OpenMP MC)
    rumoca_flight.py              6-DoF LSODA ascent runner (burnout knot, apogee root, AirBrakes)
    examples.py                   Official RocketPy flights (Bella Lui, NDRT, Cavour, Camões) & Calisto MC
    validate_examples.py          Real-flight telemetry validation, runtime comparison, JSON & plots
    benchmark_monte_carlo.py      CPU-only Calisto Monte Carlo benchmark (RocketPy vs Rumoca C99/OpenMP)
docs/nesc_formulation.md          NESC assumptions, jet-damping proof, discrepancy fixes, MultiBody trade-off
docs/nesc_errata.md               Complete 16-item catalog of NESC doc mistakes, mismatches, and archive defects
third_party/
  cmsis_dsp/                      Unmodified ARM CMSIS-DSP f64 matrix subset (Apache-2.0)
  quaternion/                     Unmodified MartinWeigel/Quaternion (ISC)
  simupy_flight/                  Unmodified NASA nesc_testcase_helper.py (NOSA-1.3)
tests/                            Unit, codegen/AD, plotting, RocketPy, site link-check & 37-case pytest suite
pyproject.toml                    Pytest pythonpath and Ruff linter configuration
```

### TwoStageLV: Synthetic Two-Stage LOX/RP-1 Launch Vehicle
A Rocket Lab Electron-sized two-stage LOX/RP-1 vehicle (single throttle+TVC engine per stage, 200 kg payload → 400 km circular orbit) defined in [`params/vehicle_two_stage_lv.toml`](params/vehicle_two_stage_lv.toml). It adds toggleable propellant slosh, flexible bending modes, throttle, and a GNC bending notch / Max-Q throttle bucket / axial-g limiter; all are **off** in the NESC builds, so Case 17 stays bit-identical. There is no external ground truth; verification is closed-loop (MEKF/UKF): `python3 -m examples.ascent --vehicle two_stage_lv` (see [docs/flex_slosh_plan.md](docs/flex_slosh_plan.md) and the Pages "Two-Stage LV" section). Known limitation: the ascent is not yet robust to ±15 m/s wind / ±1° pad tilt (tracked in `plan.md`).

### Minimal States (No `Modelica.Mechanics.MultiBody` Overhead)
| State | Dim | `RocketPlant6DOF` | Passive / Orbital / RocketPy Plants | Notes |
|---|---:|:---:|:---:|---|
| `r_eci` | 3 | Yes | Yes | ECI position `[m]` |
| `v_eci` | 3 | Yes | Yes | ECI velocity `[m/s]` |
| `q_ib` | 4 | Yes | Yes | Body→ECI unit quaternion `[w, x, y, z]` |
| `omega_b` | 3 | Yes | Yes | Body angular rate wrt ECI `[rad/s]` |
| `m` | 1 | Yes | — | Active total vehicle mass `[kg]` (`314→134 t`, jump `99 t`, `99→19 t`) |
| **Total** | | **14** | **13** | Index-0 explicit ODE, 0 algebraic loops |

Control inputs: `RocketPlant6DOF` (`N_U = 9` scalarized: staging flags + `F_ctrl_b`, `M_ctrl_b`); `RigidBody6DOF_Orbital` (`N_U = 6` scalarized: `F_ctrl_b`, `M_ctrl_b`); `RocketPyPlant6DOF` (`N_U = 7` scalarized: `motor_on` + `F_aero_ext_b`, `M_aero_ext_b`). For closed-loop navigation, `StrapdownINS` adds a 16-state IMU-origin model (`r_imu_eci[3]`, `v_imu_eci[3]`, `q_ib[4]`, `b_g[3]`, `b_a[3]`) with `N_U = 6` IMU inputs (`f_imu_b[3]`, `omega_imu_b[3]`) and fixed GPS lever-arm outputs.

See [docs/nesc_formulation.md](docs/nesc_formulation.md) for why explicit quaternion EOMs are used instead of `Modelica.Mechanics.MultiBody` in Rumoca 0.11.1, and for the analytical proof of jet damping (`k_jet = 0.5`).

---

## Automatic Differentiation (AD) & Jacobians

All three controlled plants and the `StrapdownINS` navigation model export explicit, loop-free RHS functions `rhs(t, x, u, p)` supporting exact **CasADi symbolic** and **JAX forward-mode** AD Jacobians (`∂f/∂x`, `∂f/∂u`) for EKF/UKF estimation, trajectory optimization, and NMPC:

| Plant / Model | Generated Modules | State Jacobian `Jx` | Input Jacobian `Ju` | Verified Conditions |
|---|---|---:|---:|---|
| `RocketPlant6DOF` | `build/casadi/RocketPlant6DOF_casadi.py`<br>`build/jax/RocketPlant6DOF_jax.py` | `14×14` | `14×9` | Exact lookup tables (`use_smooth_aero = 0.0`) & C∞ smooth surrogate (`1.0`); nonzero wrench sensitivities; `jax.jit(jax.vmap(...))` in `float64` |
| `RigidBody6DOF_Orbital` | `build/casadi/RigidBody6DOF_Orbital_casadi.py`<br>`build/jax/RigidBody6DOF_Orbital_jax.py` | `13×13` | `13×6` | GEM-T1 `8×8`, Sun/Moon 3rd-body, MET thermosphere, gravity-gradient torque; `jax.jit(jax.vmap(...))` in `float64` |
| `RocketPyPlant6DOF` | `build/casadi/RocketPyPlant6DOF_casadi.py`<br>`build/jax/RocketPyPlant6DOF_jax.py` | `13×13` | `13×7` | Tabulated motor/env/Barrowman surfaces & additive external aero wrench (`F_aero_ext_b`, `M_aero_ext_b`); `jax.jit(jax.vmap(...))` in `float64` |
| `StrapdownINS` | `build/casadi/StrapdownINS_casadi.py`<br>`build/jax/StrapdownINS_jax.py` | `Φ_15` (`15×15`) | `Γ_15` (`15×6`) | Discrete error-state MEKF Jacobians (`Φ_15`, `Γ_15`, `H_6x15`) compiled to `build/libins_mekf_jac.so` and verified against CasADi AD and finite differences |

```python
import casadi as ca
import jax, jax.numpy as jnp

# CasADi symbolic Jacobians (after `make all`)
t_s, x_s, u_s, p_s = ca.MX.sym("t"), ca.MX.sym("x", 14), ca.MX.sym("u", 9), ca.MX.sym("p", len(ca_mod.DEFAULT_P))
xdot = ca_mod.rhs(t_s, x_s, u_s, p_s)
Jx_fn = ca.Function("Jx", [t_s, x_s, u_s, p_s], [ca.jacobian(xdot, x_s)])
Ju_fn = ca.Function("Ju", [t_s, x_s, u_s, p_s], [ca.jacobian(xdot, u_s)])

# JAX forward-mode AD Jacobian (float64)
Jx_jax = jax.jit(jax.jacfwd(lambda x: jx_mod.rhs(t_val, x, u_val, p_val)))(x_val)
```

All CasADi symbolic and JAX `jit`/`vmap`/`jacfwd` checks are enforced in [tests/test_codegen_and_ad.py](tests/test_codegen_and_ad.py).

---

## Quick Start

```bash
# 1. Install core dependencies (+ optional RocketPy real-flight validation deps)
pip install -r requirements.txt -r requirements-rocketpy.txt

# 2. Fetch pinned RocketPy datasets & run the full local pipeline (-> build/site/index.html):
make rocketpy-fetch
make pipeline
```

Individual `Makefile` targets: `make fetch`, `make rocketpy-fetch`, `make all`, `make sim`, `make ascent-orbit`, `make validate`, `make simupy-plots`, `make rocketpy-validate`, `make rocketpy-mc`, `make test`, `make benchmark`, `make pages`, `make secret-check`, and `make clean`.

### Automated CI Pipelines (GitHub Actions)
- **[`.github/workflows/ci.yml`](.github/workflows/ci.yml):** Runs on pushes and PRs to `main` (and manual dispatch). Executes **Gitleaks** (`gitleaks/gitleaks-action@v3`) secret scanning and internal path hygiene, caches NESC and RocketPy reference data (`nesc-ref-v4`), compiles all Modelica plants to C99/CasADi/JAX, runs C99 and Python check-cases, RocketPy real-flight validations and Calisto Monte Carlo CPU benchmarks, SimuPy-style plots, `pytest` (JUnit XML), HIL/JAX benchmarks, builds `build/site/` via `python3 -m validation.pages`, and uploads `rumoca-6dof-artifacts` and `pages-site`.
- **[`.github/workflows/pages.yml`](.github/workflows/pages.yml):** Deploys the `pages-site` artifact from each successful `6-DoF CI Pipeline` run on `main` (or manual dispatch) directly to [GitHub Pages](https://zuorenchen.github.io/rumoca-6dof-rocket-check-case/).
- **[`.github/workflows/rumoca-compat.yml`](.github/workflows/rumoca-compat.yml):** Runs weekly (Mondays 06:00 UTC) and on manual dispatch against the latest PyPI `rumoca` release to catch upstream compiler regressions early.

---

## License

Original code in this repository is licensed under the [MIT License](LICENSE).

Third-party files remain subject to their original licenses:
- [`third_party/cmsis_dsp/`](third_party/cmsis_dsp/NOTICE.md) — ARM CMSIS-DSP `f64` matrix subset (Apache-2.0, [`LICENSE`](third_party/cmsis_dsp/LICENSE)).
- [`third_party/quaternion/`](third_party/quaternion/NOTICE.md) — MartinWeigel/Quaternion (ISC, [`LICENSE-ISC.txt`](third_party/quaternion/LICENSE-ISC.txt)).
- [`third_party/simupy_flight/`](third_party/simupy_flight/NOTICE.md) — NASA `nesc_testcase_helper.py` (NOSA-1.3, [`LICENSE`](third_party/simupy_flight/LICENSE)).
- [`validation/reentry/ref_images/`](validation/reentry/ref_images/NOTICE.md) — NASA TM-107580 Appendix F scanned plot pages (`F-5`, `F-9`, `F-20`, Dec 1991; U.S. Government public domain), mirrored from [`DyadLang/HL20Demo`](https://github.com/DyadLang/HL20Demo).
- [`params/cases/reentry/dyad_trim0_pitchpulse.json`](validation/reentry/ref_images/NOTICE.md) — numerical reference trajectory from [`DyadLang/HL20Demo`](https://github.com/DyadLang/HL20Demo) (`test/snapshots/TestHL20FullSystem_pitchpulse_sig0..4.ref`). **No `LICENSE` file is published** on `DyadLang/HL20Demo` or `DyadLang/DyadDemos` (default copyright / all rights reserved; Dyad CLI `JuliaComputing/dyad-lang` is private); excluded from this repository's MIT License.

---

## Citation

If you use this repository in your work, please cite it as:

```bibtex
@software{chen2026rumoca6dof,
  author  = {Chen, ZuoRen},
  title   = {Rumoca 6-DoF Rocket and Spacecraft Simulator -- NASA NESC Check-Case Validation},
  year    = {2026},
  url     = {https://github.com/zuorenchen/rumoca-6dof-rocket-check-case}
}
```

Check-case specifications and reference data are from NASA/TM-2015-218675 (*Further Development of Verification Examples for Six-Degree-of-Freedom Flight Simulation*, NASA Engineering and Safety Center, 2015).
