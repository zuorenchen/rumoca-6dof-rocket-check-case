# Project Roadmap (`plan.md`)

## Top-Level Objective

**Unified General 6-DoF Rigid-Body Model (`RigidBody6DOF.mo`)** capable of completing all check-cases across four categories using parameter-selectable **Environment**, **Aerodynamics**, and **Propulsion / Thrust** modules:

| Category | Status | Scope / Reference |
|---|---|---|
| **1. Atmosphere** | Completed | NASA NESC 2015 `Atmos 01–10` + `Case 17` *(F-16 `Atmos 11–16` ignored)* |
| **2. Orbital** | Completed | NASA NESC 2015 `Orbit 02–11` (26 scenarios) |
| **3. Lunar** | Planned (Phase 4) | NASA NESC 2023 Lunar Check-Cases (`https://nescacademy.nasa.gov/flightsim/2023`, Cases `1–9b`) |
| **4. Reentry** | Planned (Phase 4) | NASA HL-20 Lifting Body (`NASA-TM-107580`, Real-Time Simulation Model) |

> **Architecture note:** A single general `RigidBody6DOF.mo` (13-state inertial 6-DoF core + optional mass state, full symmetric 3×3 inertia tensor, external wrench inputs, and sensor-offset outputs) can cover all four categories. Lightweight toggles (central body, gravity order ≤ 8×8, 3rd-body, gravity-gradient, atmosphere/wind, simple aero, thrust) are runtime parameters driven by `parameter.toml`, while heavy data tables (Lunar 320×320 GRAIL harmonics and HL-20 multi-dimensional aero tables) use compile-time `Boolean` switches or loop/table evaluation to keep C99/CasADi/JAX codegen compact and fast.

> **Workflow:** Work on a feature branch (`feat/unified-6dof-model`), commit and push frequently, validate via GitHub Actions CI, and continue working while pipeline runs complete.

---

## Execution Phases

### Phase 1: Validation vs. Examples Boundary & Webpage Refactor — ✅ Completed
- Renamed `notebooks/` → `examples/` and moved `benchmark.py`, `ascent/`, and `rocketpy_bridge/` into `examples/` so `validation/` holds strictly verification check-cases.
- Refactored `validation/pages/` into top-level **Validation** (1. Atmosphere incl. Case 17 excl. F-16, 2. Orbital, 3. Lunar placeholder, 4. Reentry HL-20 placeholder, 5. SimuPy) and **Examples** (1. Run Time Benchmarks, 2. RocketPy & Monte Carlo, 3. Ascent-to-Orbit, 4. Two-Stage LV, 5. Codegen) sections.
- Enabled GitHub Actions CI on `feat/**` branches for continuous pipeline validation.

### Phase 2: Unified General `RigidBody6DOF.mo` Model — ✅ Completed
- Added [`RocketModel/Plant/RigidBody6DOF.mo`](RocketModel/Plant/RigidBody6DOF.mo) (14 states, `N_U = 9`, `0` algebraic loops, balanced & matched across `c-ode`, `casadi-ode`, `jax-ode`, `rust-fixed-ode`) with runtime parameter selectors:
  - `env_mode`: `0` Earth atmos (WGS-84/sphere, J2/1/r², US76 + wind), `1` Earth orbital (IAU-76/80/82, GEM-T1 `0/4/8`, Sun+Moon 3B, MET/const), `2` central-body space / Lunar hook.
  - `aero_mode`: `0` off, `1` isotropic drag + damping, `2` NESC rocket aero, `3` lifting-body hook (HL-20).
  - `prop_mode`: `0` constant mass + full symmetric 3×3 `I`, `1` variable-mass staged rocket + jet damping.
  - Offset sensor outputs `r_sensor_eci`, `v_sensor_eci` (driven by `r_sensor_b`) ready for Lunar Cases `9–9b`.
- Avoided Rumoca `0.11.1` constant-folding of top-level `if <parameter>` branches using scalar indicator functions (`indEq0/1/2`, `indGe1`) and linear blending weights.
- Verified **exact `0.000e+00` RHS parity** across all 39 operating points covering all 37 existing check-cases (`tests/test_unified_model.py`).

### Phase 3: Per-Case `parameter.toml` Configuration — ✅ Completed
- Added declarative TOML loader [`sim/py/case_config.py`](sim/py/case_config.py).
- Generated all 37 per-case configs under `params/cases/atmosphere/` (`atmos_01..10.toml`, `atmos_17.toml`) and `params/cases/orbital/` (`orbit_02..11.toml`), plus Phase 4 placeholders under `params/cases/{lunar,reentry}/README.md`.
- Wired [`sim/py/run_nesc.py`](sim/py/run_nesc.py) to load every check-case from its `*.toml` and execute the single compiled `unified` (`RigidBody6DOF`) plant.

### Phase 4: Add Lunar and Reentry Check-Cases
- **Lunar (NESC 2023):**
  - Implement Moon-centered inertial (`MI`) / Moon Principal Axis (`PA`) orientation, DE440 Sun/Earth ephemerides, GRAIL 8×8 and 320×320 gravity models, Cylinder & Apollo LM body configs, sensor-offset outputs, and Case `9b` open-loop moment profile.
  - Fetch NESC 2023 reference datasets, add `parameter.toml` for Lunar Cases `1–9b`, integrate into CI, and replace the Lunar placeholder on the Validation page.
- **Reentry (NASA HL-20, `NASA-TM-107580`):**
  - Implement HL-20 mass/inertia properties, aerodynamic model (subsonic/supersonic tables & control surfaces), and atmospheric entry/glide check-cases.
  - Add `parameter.toml` configs, verification tests in CI, and replace the Reentry placeholder on the Validation page.

---

## Nice to Have

### 1. Real-Time HIL Loop (C99 / `rust-fixed-ode` / FMI)
- Wrap the `~767 ns` C99 RHS (or Rumoca's `rust-fixed-ode` / `fmi2` / `fmi3` export) in a paced `1 kHz` real-time loop with UDP/MAVLink/serial I/O to a flight controller, including sensor/actuator delay sweeps.

### 2. Vectorized RL / ML Training Environment (JAX)
- Wrap `build/jax/RocketPlant6DOF_jax.py` (`1.370 × 10⁵ env-steps/s` CPU, GPU-ready) into a batched `Gymnasium`/JAX environment with wind-shear, mass, and `Isp` domain randomization.

### 3. Toggleable High-Fidelity Rocket Extensions (CI-Protected)
- Extend the 25-state `RocketPlant6DOF` (`enable_tvc/imu/gps = true`) with toggleable propellant sloshing pendulum modes, flexible structural bending modes, and throttleable booster-landing retropropulsion while keeping the 14-state `RocketPlant6DOF` Case 17 build locked under `9 ft` in CI.

### 4. TwoStageLV Flex/Slosh Follow-ups
- Slosh unit tests: pendulum frequency vs Dodge (<0.5 %) and damping log-decrement.
- Zero-g free-float momentum conservation (`1e-10`) and empty-tank smoothness / finite Jacobians.
- Flex `f1(m)`/`f2(m)` scheduling and IMU coupling tests; 4-way ablation test (rigid / +slosh / +flex / +both).
- Dispersion robustness: TwoStageLV ascent currently fails at ±15 m/s wind and ±1° pad tilt (no apogee-trim feedback; naive trim made nominal worse). Re-tune kick/Max-Q throttle or add better S1 pitch law; add crosswind/tilt tests.

### 5. F-16 Atmospheric Check-Cases (`Atmos 11` – `Atmos 16`)
- Port F-16 multi-dimensional aerodynamic/propulsion lookup tables (`F16_aero.dml`, `F16_prop.dml`) and trim solver.
- Validate subsonic/supersonic trim (`Atmos 11`, `12`), maneuvering flight (`Atmos 13.1–13.4`), North Pole circumnavigation (`Atmos 15`), and Equator/IDL crossing (`Atmos 16`).
