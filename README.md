# Rumoca 6-DoF Rocket Simulator — NESC Check-Case Validation

[![6-DoF CI Pipeline](https://github.com/zuorenchen/rumoca-6dof-rocket-check-case/actions/workflows/ci.yml/badge.svg)](https://github.com/zuorenchen/rumoca-6dof-rocket-check-case/actions/workflows/ci.yml)

Minimal-state 6-DoF rocket & spacecraft simulator written in Modelica for [Rumoca](https://rumoca.cognipilot.org/) (`0.11.1`), paired with an external zero-delay staging controller in C99 and Python, validated against **37 NASA NESC 2015 Six-Degree-of-Freedom Flight Simulation Check-cases** (`Atmos 01–10`, `Atmos 17`, and all **26 orbital scenarios `Orbit 02–11`**; F-16 cases excluded).

- **Atmospheric Case 17 accuracy:** **8.10 ft** (Python DOP853) / **9.02 ft** (native C99 RK4, `dt = 2 ms`) 3D ECI position error vs NASA SIM 04 at `t = 200 s` — tighter than NASA's own SIM 05 (`21.80 ft`).
- **Passive Atmospheric (`Atmos 01–10`):** **0.000–0.006 ft** final position error and **0.0000–0.0046 deg** max Euler error vs SIM 04 (including spherical Earth, `1/r²`, brick damping, steady/shear wind, and Coriolis).
- **Orbital (`Orbit 02–11`, all 26 cases over 8 hr):** **0.000–0.090 m** ECI on drag-free/pulse cases (`06C`: `0.0005 m` vs `SIM C`), **1.469 m** on `105,600 km` escape (`06D`: `0.0001 m` vs `SIM C`), **0.00–0.01%** median MET density (`05A–C`), and **0.326–1.059 m** on MET drag cases (`06B, 07C/D, 11`), running in **58–150 ms** per 8 h orbit (**193k–494k× realtime**).
- **Realtime HIL (C99):** `767.0 ns` per RHS call, `319.4 ms` per 200 s flight (**626× realtime** at `dt = 2 ms`).
- **ML/RL throughput (JAX CPU `vmap + jit`):** **1.370 × 10⁵ env-steps/s** (**1,370.2× realtime** at `batch = 1024`).
- **AD Jacobians / Differentiable (EKF / NMPC / RL ready):** Exact **CasADi symbolic** (`∂f/∂x`, `∂f/∂u`) and **JAX forward-mode** (`jax.jit(jax.jacfwd(...))`) automatic-differentiation Jacobians verified finite on both `RocketPlant6DOF` (`14×14`, `14×9`) and `OrbitalSpacecraft6DOF` (`13×13`, `13×6`), with zero algebraic loops across `c-ode`, `casadi-ode`, `jax-ode`, and `rust-fixed-ode` (**53/53** pytest passing).

---

## Architecture & Module Layout

```text
modelica/RocketSim/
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
  Plant/
    CoreRigidBody6DOF.mo          Shared 13-state rigid-body EOM with full symmetric 3×3 inertia
    RigidBodyBase6DOF.mo          Shared atmospheric base (WGS-84/sphere, J2/1/r², US76, wind shear)
    PassiveBodyBase6DOF.mo        Shared constant-mass isotropic-drag base
    RocketPlant6DOF.mo            14-state variable-mass rocket plant (Atmos 17)
    PassiveSphere6DOF.mo          13-state passive sphere (Atmos 01, 04–10)
    PassiveBrick6DOF.mo           13-state asymmetric brick with rotational damping (Atmos 02–03)
    OrbitalSpacecraft6DOF.mo      13-state orbital spacecraft plant (all 26 Orbit 02–11 cases)
controller/
  staging_controller.{h,c}        External zero-delay staging state machine + CM handoff + wrench hook
sim/
  run_case17.c                    Standalone C99 runner (RK4 + bisection root landing + benchmark)
python/
  fetch_reference.py              Downloads & extracts NESC models and all 37 check-case CSV archives
  build_plants.py                 Compiles .mo plants via Rumoca into C99, CasADi, JAX, and .so libs
  ic_builder.py                   Converts geodetic/NED/LVLH ICs (incl. 2-3-1) to J2000 ECI SI state
  c_plant_wrapper.py              ctypes wrapper with dynamic y_slot/p_slot lookup
  controller.py                   Python mirror of external zero-delay staging controller + CM handoff
  run_sim.py                      Runs Atmos 01–10, 17, and Orbit 02–11 via DOP853 (exact pulse segments)
  run_ascent_to_orbit.py          Extends Atmos 17 rocket to 8 h orbital flight (launch-to-orbit verification)
  compare.py                      Computes residuals vs NESC datasets and generates validation plots
  simupy_plots.py                 Generates SimuPy-Flight-style plots reusing vendored nesc_testcase_helper.py
  benchmark.py                    C99 HIL latency/RTF and JAX vmap+jit throughput benchmarks
docs/chapter1_study.md            NESC assumptions, jet-damping proof, discrepancy fixes, MultiBody trade-off
docs/nesc_errata.md               Complete 16-item catalog of NESC doc mistakes, mismatches, and archive defects
third_party/simupy_flight/        Unmodified NASA nesc_testcase_helper.py + NOSA-1.3 LICENSE & NOTICE.md
results/validation_report.md      Full 37-case quantitative validation, errata, and benchmark tables
results/plots/                    Generated atmospheric, orbital, and SimuPy-Flight-style validation figures
tests/                            Unit, codegen/AD, plotting, and end-to-end 37-case NESC pytest suite
```

### Minimal States (No `Modelica.Mechanics.MultiBody` Overhead)
| State | Dim | `RocketPlant6DOF` | Passive / Orbital Plants | Notes |
|---|---:|:---:|:---:|---|
| `r_eci` | 3 | Yes | Yes | ECI position `[m]` |
| `v_eci` | 3 | Yes | Yes | ECI velocity `[m/s]` |
| `q_ib` | 4 | Yes | Yes | Body→ECI unit quaternion `[w, x, y, z]` |
| `omega_b` | 3 | Yes | Yes | Body angular rate wrt ECI `[rad/s]` |
| `m` | 1 | Yes | — | Active total vehicle mass `[kg]` (`314→134 t`, jump `99 t`, `99→19 t`) |
| **Total** | | **14** | **13** | Index-0 explicit ODE, 0 algebraic loops |

Control inputs: `RocketPlant6DOF` (`N_U = 9` scalarized: staging flags + `F_ctrl_b`, `M_ctrl_b`); `OrbitalSpacecraft6DOF` (`N_U = 6` scalarized: `F_ctrl_b`, `M_ctrl_b`).

See [docs/chapter1_study.md](docs/chapter1_study.md) for why explicit quaternion EOMs are used instead of `Modelica.Mechanics.MultiBody` in Rumoca 0.11.1, and for the analytical proof of jet damping (`k_jet = 0.5`).

---

## Automatic Differentiation (AD) & Jacobians

Both controlled plants export explicit, loop-free RHS functions `rhs(t, x, u, p)` supporting exact **CasADi symbolic** and **JAX forward-mode** AD Jacobians (`∂f/∂x`, `∂f/∂u`) for EKF/UKF estimation, trajectory optimization, and NMPC:

| Plant | Generated Modules | State Jacobian `Jx` | Input Jacobian `Ju` | Verified Conditions |
|---|---|---:|---:|---|
| `RocketPlant6DOF` | `build/casadi/RocketPlant6DOF_casadi.py`<br>`build/jax/RocketPlant6DOF_jax.py` | `14×14` | `14×9` | Both exact lookup tables (`use_smooth_aero = 0.0`) and C∞ smooth aero surrogate (`use_smooth_aero = 1.0`); nonzero wrench sensitivities (`F_ctrl_b`, `M_ctrl_b`); `jax.jit(jax.vmap(...))` in `float64` |
| `OrbitalSpacecraft6DOF` | `build/casadi/OrbitalSpacecraft6DOF_casadi.py`<br>`build/jax/OrbitalSpacecraft6DOF_jax.py` | `13×13` | `13×6` | All perturbations active simultaneously (GEM-T1 8×8 harmonics, Sun/Moon 3rd-body, MET thermosphere with smooth AD guards, gravity-gradient torque); `jax.jit(jax.vmap(...))` in `float64` |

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
# 1. Install Python dependencies (rumoca 0.11.x + gcc/make required)
pip install -r requirements.txt

# 2. Run the full local pipeline end-to-end:
#    fetch -> build plants & C99 runner -> simulate -> ascent-orbit -> validate/plots -> pytest -> benchmark
make pipeline
```

Individual `Makefile` targets are also available: `make fetch`, `make all`, `make sim`, `make ascent-orbit`, `make validate`, `make simupy-plots`, `make test`, `make benchmark`, `make secret-check`, and `make clean`.

### Automated CI Pipelines (GitHub Actions)
- **[`.github/workflows/ci.yml`](.github/workflows/ci.yml):** Runs on pushes and PRs to `main` (and manual dispatch). Executes **Gitleaks** (`gitleaks/gitleaks-action@v3`) secret scanning and internal path hygiene, caches NASA NESC 2015 reference data (`nesc-2015-ref-v2`), compiles Modelica plants to C99/CasADi/JAX, runs C99 and Python check-cases, posts validation & benchmark tables to the job summary, enforces `pytest` gates (JUnit XML), and uploads plots and generated code as artifacts (`retention-days: 14`).
- **[`.github/workflows/rumoca-compat.yml`](.github/workflows/rumoca-compat.yml):** Runs weekly (Mondays 06:00 UTC) and on manual dispatch against the latest PyPI `rumoca` release to catch upstream compiler regressions early.

---

## Validation Summary

| Case Group | Reference | Final Accuracy | Solve Speed (Py DOP853) |
|---|---|---:|---:|
| `Atmos 01–08` (dragless, damped brick, sphere `1/r²`, wind/shear) | NESC SIM 04 | **0.000 ft** (`≤ 0.0046°`) | `5.8–135.3 ms` (`222–5,210× RT`) |
| `Atmos 09–10` (eastward & northward cannonball) | NESC SIM 04 | **0.006 ft** (`0.0000°`) | `9.6–10.0 ms` (`2,995–3,112× RT`) |
| **`Atmos 17`** (two-stage rocket, Py DOP853 / C99 RK4) | NESC SIM 04 | **8.095 / 9.019 ft** *(SIM 05: 21.802 ft)* | `532.3 ms` / `319.4 ms` (`376×` / `626× RT`) |
| **`Ascent-to-Orbit`** (`RocketPlant6DOF`, 8 h / 3.20 orbits) | Conservation (`make ascent-orbit`) | **6.45e-13** rel J2 `E`, **2.92e-13** rel `\|h\|` | `925.4 ms` (`31,123× RT`) |
| `Orbit 02–04, 06A/C, 07A/B, 08–10` (2-body, 4×4, 8×8, 3B, pulses, GG) | NESC SIM B | **0.000–0.090 m** ECI (`0.0000–0.0001°`) | `112–134 ms` (`215k–257k× RT`) |
| `Orbit 05A–C` (MET min / mean / max solar) | NESC SIM B | **0.001 m** ECI, **0.00–0.01%** med ρ | `120–122 ms` (`237k–239k× RT`) |
| `Orbit 06D` (escape pulse to `105,600 km`) | NESC SIM B | **1.469 m** ECI (`0.0001 m` vs `SIM C`) | `58.2 ms` (`494,479× RT`) |
| `Orbit 06B, 07C/D, 11` (MET drag & full ISS 6-DoF) | NESC SIM B | **0.326–1.059 m** ECI (`≤ 0.0106°`) | `122–150 ms` (`193k–236k× RT`) |

Full tables for all 37 cases and HIL/JAX benchmarks are in [results/validation_report.md](results/validation_report.md). SimuPy-Flight-style per-case comparison plots (all 37 cases, 422 plots, gitignored) are generated locally via `make simupy-plots` (into `results/plots/simupy_style/README.md`) and uploaded in CI under the `rumoca-6dof-artifacts` artifact. The complete 16-item catalog of NASA NESC documentation mistakes, mismatches, and archive defects is in [docs/nesc_errata.md](docs/nesc_errata.md).

---

## License

Original code in this repository is licensed under the [MIT License](LICENSE).

Third-party files under [`third_party/simupy_flight/`](third_party/simupy_flight/NOTICE.md) remain subject to their original license (NASA Open Source Agreement Version 1.3, [`third_party/simupy_flight/LICENSE`](third_party/simupy_flight/LICENSE)).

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
