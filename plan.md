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
- Added hybrid [`RocketModel/Plant/RigidBody6DOF.mo`](RocketModel/Plant/RigidBody6DOF.mo) combining **compile-time `Boolean` switches** (`enable_earth_atmos`, `enable_earth_orbital`, `enable_propulsion`, plus Phase 4 hooks `enable_lunar_env`, `enable_hl20_aero`) with **runtime lightweight parameter toggles** (`env_mode`, `aero_mode`, `prop_mode`, `grav_order`, `use_third_body`, `use_grav_gradient`, `atmos_mode`, `CD`/damping, `use_spherical_earth`, wind, `r_sensor_b`, `k_jet`).
- Produces both the all-in-one 14-state `unified` build (2.7 MB C99) and lean builds: `unified_atmos` (13 states, 273 KB C99), `unified_rocket` (14 states, 403 KB C99), and `unified_orbital` (13 states, 2.4 MB C99) — all balanced, matched, and `0` algebraic loops across `c-ode`, `casadi-ode`, `jax-ode`, and `rust-fixed-ode`.
- Avoided Rumoca `0.11.1` constant-folding of top-level `if <parameter>` branches using scalar indicator functions (`indEq0/1/2`, `indGe1`) and linear blending weights.
- Verified **exact `≤ 1e-12` RHS parity** for both `unified` and the lean hybrid builds across all 39 operating points covering all 37 existing check-cases (`tests/test_unified_model.py`).
- Parallelized `sim/py/build_plants.py` (`ProcessPoolExecutor`, `--jobs`) and `pytest` (`pytest-xdist -n auto`) to speed up CI.

### Phase 3: Per-Case `parameter.toml` Configuration — ✅ Completed
- Added declarative TOML loader [`sim/py/case_config.py`](sim/py/case_config.py).
- Generated all 37 per-case configs under `params/cases/atmosphere/` (`atmos_01..10.toml`, `atmos_17.toml`) and `params/cases/orbital/` (`orbit_02..11.toml`), plus Phase 4 placeholders under `params/cases/{lunar,reentry}/README.md`.
- Wired [`sim/py/run_nesc.py`](sim/py/run_nesc.py) to load every check-case from its `*.toml` and execute on the lean hybrid builds (`unified_atmos`, `unified_rocket`, `unified_orbital`) while remaining compatible with the all-in-one `unified` binary.

### Phase 4: Add Lunar and Reentry Check-Cases — ✅ Completed

Phase 4 extends the hybrid [`RigidBody6DOF.mo`](RocketModel/Plant/RigidBody6DOF.mo) plant via its compile-time hooks (`enable_lunar_env`, `enable_hl20_aero`) and declarative `params/cases/{lunar,reentry}/*.toml` configs, then replaces the two Validation placeholders on GitHub Pages.

---

#### Phase 4A: Lunar Check-Cases (NASA NESC 2023, `NESC-RP-23-01853`)

**Primary References & Datasets:**
- Website & raw CSV ensemble (8 NASA sims + `Ref 01`): `https://nescacademy.nasa.gov/flightsim/2023` (`/workshop/FlightSim/2023/...`)
- Reports: `NESC-RP-23-01853` Vol. I & Vol. 2 Pt. 1 App. A, plus `AAS_ExpandedCheckCases09192024.pdf`
- Time & constants: UTC with `TAI - UTC = 37 s`, `DUT1 = 0.0 s`, `TT = UTC + 69.184 s`, J2000 epoch `JD 2451545.0`; DE440 ephemerides; Newtonian `R_moon = 1737.400 km`, `GM_moon = 4902.8001184575496 km³/s²` (Case 1) and GRAIL `GM` / reference radius for GRAIL cases.

**1. Check-Case Matrix (17 Scenarios, `dt_out = 60 s`, Gravity Gradient Off in all 17):**
| Case(s) | Body | Gravity | Sun/Earth 3B | Duration | Special Features |
|---|---|---|---:|---:|---|
| `Lunar_01` | Cylinder | Inverse-square | Off | 28,800 s (8 h) | Baseline Keplerian propagation (`Ref 1` ICs) |
| `Lunar_02` | Cylinder | GRAIL `8×8` | Off | 28,800 s | Low-fidelity lunar harmonics (`Ref 1` ICs) |
| `Lunar_03` | Cylinder | GRAIL `320×320` | Off | 28,800 s | High-fidelity lunar harmonics (`Ref 1` ICs) |
| `Lunar_04` | Apollo LM | GRAIL `8×8` | Off | 28,800 s | High circular orbit |
| `Lunar_05`, `5A` | Apollo LM | GRAIL `8×8` | On | 28,800 s | High circular + Sun/Earth 3B (`5A`: tumbling) |
| `Lunar_06`, `6A` | Cylinder | GRAIL `8×8` | On | 100,800 s (28 h) | Highly elliptical (`6A`: zero inertial rate) |
| `Lunar_07` | Apollo LM | GRAIL `8×8` | On | 100,800 s | Highly elliptical Apollo LM |
| `Lunar_08`, `8a–8d` | Apollo LM | GRAIL `8×8` | On | 604,800 s (7 d) | Gateway-like NRHO (`TA=180°`, `TA=0°`, `Δr`, `Δv`) |
| `Lunar_09`, `9a`, `9b` | Apollo LM | GRAIL `8×8` | On | 28,800 s | Polar orbit; Sensor Pos A `[1, 0, 0] m` (`9`), Pos B `[0.5, 1.0, -2.0] m` (`9a`, `9b`); `9b` adds 12-phase 60 s periodic open-loop moment profile (`Mx=5, My=4, Mz=2.5 N·m`, period `720 s`, `t_0=30 s`) |

**2. Reference Bodies (from `/flightsim/2023/bodies`):**
- **Cylinder:** `m = 1000 kg`, `Ixx = 500`, `Iyy = Izz = 12250 kg·m²`, off-diagonals `0`.
- **Apollo Model:** `m = 16642.0 kg`, `Ixx = 36502.7`, `Iyy = 38372.4`, `Izz = 36514.9`, `Ixy = -27.1`, `Iyz = 1152.4`, `Izx = 233.2 kg·m²` (verify sign convention against `NESC-RP-23-01853` Vol. I).

**3. Modeling & Architecture Steps:**
- **Step 4A.1 — Reference Fetcher & Parser (`validation/fetch_lunar_reference.py`):**
  - Download & cache NESC 2023 `Lunar_*_sim_*.csv` (and `ref_01.csv`), GRAIL spherical harmonics coefficient file (`GRGM` / PDS), and DE440 SPICE kernel (`de440.bsp`, `moon_pa_de440_200625.bpc`, `moon_080317.tf` / `pck`) into `reference/lunar/` (cached in CI).
  - Verify exact GRAIL model version (`GM`, `R_ref`, normalization) and Apollo inertia sign convention from `NESC-RP-23-01853` Vol. I before coding equations.
- **Step 4A.2 — Lunar Environment & Ephemeris (`RocketModel/Environment/`):**
  - **Frames:** Moon-Centered Inertial `MI` (EMEJ2000-aligned), Moon Principal Axis `PAM` (DE440 libration), Moon Mean Earth `MEM` (constant PA↔ME rotation), Vehicle Orbit `VO` (LVLH: `+Z` nadir, `+Y` right / `-h`), and Lunar Polar Stereographic (`LPS`) map projection (post-processed).
  - **DE440 Ephemeris & Libration Strategy:** Because DE440 Chebyshev polynomials span ~100 MB (unsuitable to embed verbatim in Modelica), pre-fit compact smooth Chebyshev/cubic-spline tables over each scenario's exact `[t_0, t_end]` window (8 h, 28 h, or 7 d — only a few dozen knots at `< 1 mm` / `< 1e-10 rad` accuracy) from `jplephem` / `spiceypy` and pass them as fixed-size parameters (or external C callback) to `LunarEnvironment.mo`.
  - **GRAIL `8×8` (`RocketModel/Environment/LunarGravity8x8.mo`):** Pure Modelica Cunningham recursion (same pattern as `GravityHarmonics.mo`), compiled into lean `unified_lunar` (`enable_lunar_env = true`, 13 states, ~250–400 KB C99, full CasADi/JAX AD support).
  - **GRAIL `320×320` (Case `Lunar_03`):** ~51,500 Stokes coefficients would explode Rumoca AST unrolling if written as scalar Modelica equations. Implement as a dedicated C99 runtime harmonic evaluator (static/runtime-loaded GRAIL table with Clenshaw/Holmes-Featherstone recursion in `sim/c/grail320.c`) coupled to `RigidBody6DOF` via the existing external force input (`F_ctrl_b` or a clean C wrapper around `unified_lunar`), keeping `unified_lunar` fast and AD-clean for all other 16 cases.
- **Step 4A.3 — `RigidBody6DOF.mo` Integration (`enable_lunar_env = true`):**
  - Wire `env_mode = 2` when `enable_lunar_env = true` to evaluate `M_mi_to_pam`, GRAIL `0/8` harmonics, Sun + Earth 3rd-body perturbations in `MI`, `PAM`/`MEM` lat/lon, IAU-2015 sphere altitude (`R = 1737.4 km`), and offset-sensor kinematics (`miSensedPositionOfSensor`, `miSensedVelocityOfSensor`, and `miSensedAccelOfSensor` including `α × r + ω × (ω × r)`).
  - Add `unified_lunar` to `sim/py/build_plants.py` and `sim/py/plant_wrapper.py`.
- **Step 4A.4 — Per-Case TOMLs, Runner, Validation & Dashboard:**
  - Create `params/cases/lunar/lunar_01.toml` … `lunar_09b.toml` (all 17 cases), including `[[pulses]]` or periodic moment schedule config for `Lunar_09b` (`[30 + 60*(p-1) + 720*x, +60)` exact segment boundaries for `DOP853`).
  - Add `sim/py/run_lunar.py` (or extend `run_nesc.py`), `validation/lunar/` metrics/plots comparing against the 8-sim NASA ensemble (`miPosition`, `miVelocity`, `pamPosition`, `quaternionWrtMi`, `quaternionWrtVo`, `bodyAngularRateWrtMi`, sensor offset states).
  - Add `tests/test_lunar_validation.py`, a parallel `lunar-validation` job in `.github/workflows/ci.yml`, and replace the Lunar placeholder in `validation/pages/sections.py`.

---

#### Phase 4B: Reentry Check-Cases (NASA HL-20 Lifting Body, `NASA-TM-107580`)

**Primary References & Datasets:**
- Technical report: E. B. Jackson, C. I. Cruz, W. A. Ragsdale, *"Real-Time Simulation Model of the HL-20 Lifting Body"*, **NASA TM-107580**, July 1992.
- Public aerodynamic database (DAVE-ML ANSI/AIAA S-119): `https://www.daveml.org/examples/HL20_aero.dml.gz`
  - **Scope:** Valid over `Mach ∈ [0.3, 4.0]` (subsonic, transonic, supersonic), polynomial buildup in powers of `α` (`α⁰, α¹, α², α³`) with `361` variables, `241` functions, `72` gridded tables, `8` breakpoint sets (`XMACH1_PTS`, `ALPHA_LIM_MACH_PTS`, `DBFU_PTS`, `DBFL_PTS`, `DWF_PTS`, `DRUD_PTS`, `HOB_PTS`, `DLG_PTS`).
  - **Reference geometry (from `HL20_aero.dml`):** `S_ref = 286.45 ft²`, `c_bar = 28.240 ft`, `b_span = 13.890 ft`, `X_mrc = 0.5400 MAC`.
  - **16 Aero Inputs:** `alpha_deg`, `beta_deg`, `mach`, `p, q, r [rad/s]`, `V_tas [ft/s]`, `h_rwy [ft]`, 4 body flaps (`DBFUL`, `DBFUR`, `DBFLL`, `DBFLR`), 2 wing flaps (`DWFL`, `DWFR`), rudder (`DRUD`), landing gear (`DLG`).
  - **6 Aero Outputs:** `CL`, `CD`, `CY`, `CR` (roll), `CM` (pitch), `CN` (yaw) + CG-to-MRC moment transfer.
  - **Built-in Verification:** **24 NASA `staticShot` aero check-cases** embedded directly inside `HL20_aero.dml` (exact 14-digit reference outputs), plus **TM-107580 documented trim conditions** (subsonic/transonic/supersonic) and **Appendix F pitch-pulse closed-loop time history**.

**1. Modeling & Architecture Steps:**
- **Step 4B.1 — Asset Fetcher & DAVE-ML Code Generator (`tools/gen_hl20_aero.py`):**
  - Fetch & SHA-256-pin `HL20_aero.dml.gz` into `reference/hl20/` (and extract mass/inertia/CG/actuator/control-law parameters from `NASA-TM-107580` into `params/vehicle_hl20.toml`).
  - Write a deterministic parser/generator (`tools/gen_hl20_aero.py`) that converts `HL20_aero.dml` into:
    1. A clean **C99 static-table evaluator** (`RocketModel/Generated/hl20_aero_tables.c/.h`, zero dynamic allocation) **and/or** a compact Modelica package `RocketModel/Generated/HL20Aero.mo` (benchmarking Rumoca compile time & C99/CasADi/JAX size on the 72 gridded tables first; if pure Modelica exceeds ~2 MB or slows compilation, keep the 1D/2D `Table1D`/`Table2D` lookup compact or evaluate via a clean C99 bridge for scalar sims and JAX `jnp.interp` for batched rollouts).
  - **Gate 1 (Aero Static Verification):** Verify all **24 NASA `staticShot` check-cases** in `HL20_aero.dml` match to `< 1e-10` on `CL, CD, CY, CR, CM, CN`.
- **Step 4B.2 — `RigidBody6DOF.mo` Integration (`enable_hl20_aero = true`):**
  - Extend `RigidBody6DOF.mo` when `enable_hl20_aero = true` (`env_mode = 0`, `aero_mode = 3`, `prop_mode = 0`, 13 states) with the 8 control-surface inputs (`DBFUL..DLG`), HL-20 full symmetric 3×3 inertia tensor (`Ixx, Iyy, Izz, Izx`), stability-axis (`CL, CD`) → body-axis (`Fx, Fy, Fz`) force rotation, and CG/MRC moment transfer.
  - Add lean build target `unified_hl20` (`enable_earth_atmos = true, enable_earth_orbital = false, enable_propulsion = false, enable_hl20_aero = true`) to `sim/py/build_plants.py` and `sim/py/plant_wrapper.py`.
- **Step 4B.3 — Control Laws, Trim Solver & Check-Case Suite:**
  - Implement a 6-DoF numerical trim solver (`sim/py/hl20_trim.py`, matching TM-107580 steady glide & level-flight trim points across subsonic `M = 0.3–0.8`, transonic `M = 0.95–1.2`, and supersonic `M = 2.0–4.0`).
  - Implement TM-107580 longitudinal/lateral-directional control laws & surface mixer (body-flap/wing-flap/rudder allocation + actuator rate/position limits) in `controller/hl20_fcs.py` (or C99) for closed-loop validation.
  - Define declarative check-cases under `params/cases/reentry/`:
    1. `hl20_static_24.toml` — All 24 DAVE-ML `staticShot` aero verification points (`< 1e-10` tolerance).
    2. `hl20_trim_subsonic.toml` / `hl20_trim_supersonic.toml` — Open-loop 6-DoF trimmed glide at documented TM-107580 Mach/altitude points (verify zero angular/rate drift & glide ratio `L/D`).
    3. `hl20_pitch_pulse.toml` — Closed-loop pitch-pulse response validated against TM-107580 Appendix F time history (`α`, `q`, `θ`, `δ_bf`, `V`, `h`).
    4. `hl20_entry_glide.toml` — Full supersonic-to-subsonic atmospheric reentry/TAEM glide (`M = 4.0 → 0.3`, `h ≈ 100 kft → approach`) exercising continuous Mach regime transitions on `unified_hl20` over WGS-84 + US76.
- **Step 4B.4 — Validation, CI & Dashboard:**
  - Add `validation/reentry/` metrics & plots (24-shot aero residual table, trim envelope `L/D` & `α_trim(M)`, Appendix F pitch-pulse overlay, and `M = 4 → 0.3` glide trajectory).
  - Add `tests/test_hl20_validation.py`, a parallel `reentry-validation` job in `.github/workflows/ci.yml`, and replace the Reentry placeholder in `validation/pages/sections.py`.

---

#### Phase 4 Engineering Risks & Mitigations
1. **GRAIL `320×320` codegen blowup (`Lunar_03`):** Mitigated by keeping `8×8` in pure Modelica (`unified_lunar`) and evaluating `320×320` via a dedicated C99 Holmes-Featherstone kernel.
2. **DE440 ephemeris size (~100 MB):** Mitigated by caching `de440.bsp` in CI (`reference/lunar/`) and fitting compact per-case Chebyshev/spline segments for the Modelica/C99 RHS (`< 1 mm` accuracy).
3. **HL-20 `HL20_aero.dml` 72-table compile size:** Mitigated by auto-generating from DAVE-ML (`tools/gen_hl20_aero.py`), gating with `enable_hl20_aero = true` so other builds pay zero cost, and gating all 24 NASA `staticShot`s to `< 1e-10` before running any 6-DoF trajectory.
4. **Inertia & sign conventions:** Verify Apollo LM off-diagonal inertia signs (`-Ixy, -Iyz, -Izx` vs `+`) against `Lunar_05A`/`Lunar_09b` and HL-20 body/wind/control-surface sign conventions (`+` trailing edge down; `+` rudder trailing edge left) against the 24 `staticShot`s on day one.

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
