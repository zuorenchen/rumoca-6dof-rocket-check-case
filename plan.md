# Project Roadmap (`plan.md`)

**Current baseline (`main`, CI green):**
- **Models & Codegen:** Shared `CoreRigidBody6DOF` → `RigidBodyBase6DOF` / `PassiveBodyBase6DOF` hierarchy powering `RocketPlant6DOF` (14 states), `PassiveSphere6DOF` (13), `PassiveBrick6DOF` (13), and `OrbitalSpacecraft6DOF` (13) compiled via Rumoca `0.11.1` to `c-ode`, `casadi-ode`, `jax-ode`, and `rust-fixed-ode` with `0` algebraic loops and verified CasADi/JAX AD Jacobians.
- **Validation:** **37 NASA NESC 2015 check-cases** passing (`Atmos 01–10` at `0.000–0.006 ft`, `Atmos 17` at `8.10 ft` Py / `9.02 ft` C99 vs SIM 04, and all 26 orbital cases `Orbit 02–11` vs SIM B), with all 16 discovered NESC doc/dataset discrepancies cataloged in [`docs/nesc_errata.md`](docs/nesc_errata.md).
- **CI & Artifacts:** `53/53` pytest passing, Gitleaks (`gitleaks-action@v3`) + internal path hygiene, **422 SimuPy-Flight-style comparison plots** (`python/simupy_plots.py`, reusing vendored `third_party/simupy_flight/nesc_testcase_helper.py`), and 8 h two-stage rocket ascent-to-orbit verification (`python/run_ascent_to_orbit.py`) uploaded in `rumoca-6dof-artifacts`.

---

## Next Steps (Medium Priority)

### 1. Closed-Loop TVC & Optimal Ascent Guidance (CasADi NMPC / LQR)
- Map physical nozzle-gimbal angles `(δ_pitch, δ_yaw)` to body force/moment (`F_ctrl_bx..bz`, `M_ctrl_bx..bz`) with zero extra states (plus optional 1st-order actuator lag for robustness studies).
- Use `build/casadi/RocketPlant6DOF_casadi.py` (`use_smooth_aero = 1.0`) and its symbolic Jacobians (`∂f/∂x`, `∂f/∂u`) to solve an optimal gravity-turn / orbit-insertion trajectory and track it in closed loop.

### 2. 13-State Error-State MEKF Navigation Filter
- Pair the compiled CasADi/JAX state & input Jacobians with simulated strapdown IMU and GNSS measurements.
- Validate filter convergence across max-Q and the discrete `4.623662 m` staging CM kinematic handoff.

### 3. Real-Time HIL Loop (C99 / `rust-fixed-ode` / FMI)
- Wrap the `~767 ns` C99 RHS (or Rumoca's `rust-fixed-ode` / `fmi2` / `fmi3` export) in a paced `1 kHz` real-time loop with UDP/MAVLink/serial I/O to a flight controller, including sensor/actuator delay sweeps.

### 4. Vectorized RL / ML Training Environment (JAX)
- Wrap `build/jax/RocketPlant6DOF_jax.py` (`1.370 × 10⁵ env-steps/s` CPU, GPU-ready) into a batched `Gymnasium`/JAX environment with wind-shear, mass, and `Isp` domain randomization.

### 5. Toggleable High-Fidelity Rocket Extensions (CI-Protected)
- Add toggleable propellant sloshing pendulum modes, flexible structural bending modes, and throttleable booster-landing retropropulsion while keeping Case 17 locked under `9 ft` in CI.

---

## Very Low Priority

### 6. F-16 Atmospheric Check-Cases (`Atmos 11` – `Atmos 16`)
- Port F-16 multi-dimensional aerodynamic/propulsion lookup tables (`F16_aero.dml`, `F16_prop.dml`) and trim solver.
- Validate subsonic/supersonic trim (`Atmos 11`, `12`), maneuvering flight (`Atmos 13.1–13.4`), North Pole circumnavigation (`Atmos 15`), and Equator/IDL crossing (`Atmos 16`).

---

## Completed Milestones

- [x] **Refactor `RocketSim.Plant` with Shared Base Models (`extends`):** Extracted `CoreRigidBody6DOF`, `RigidBodyBase6DOF`, and `PassiveBodyBase6DOF`; refactored all 4 plant models with `0` algebraic loops across all 4 Rumoca targets.
- [x] **Environmental Models:** Steady & 2D wind shear (`Atmos 07–08`), equal-area spherical Earth & `1/r²` gravity (`Atmos 04–05`), brick rotational damping (`Atmos 03`), IAU-76/80/82/94 `EarthOrientation.mo`, GEM-T1 `4×4`/`8×8` `GravityHarmonics.mo` + gravity-gradient torque, analytic Sun/Moon `ThirdBodyEphemeris.mo`, and Jacchia 1970 / MET `ThermosphereMET.mo`.
- [x] **All 37 Non-F-16 NESC Check-Cases:** Validated `Atmos 01–10`, `Atmos 17`, and all 26 orbital scenarios `Orbit 02–11` (`181k–529k×` RT on 8 h orbits).
- [x] **Two-Stage Rocket Ascent-to-Orbit Continuation (`python/run_ascent_to_orbit.py`):** Verified end-to-end launch-to-orbit capability in unmodified `RocketPlant6DOF` (`54.0°` launch pitch, `160 s` coast → `148.5 × 6,009 km` sustained orbit, `3.20` revolutions in 8 h at `31,123×` RT, `6.45e-13` rel J2 energy drift, `2.92e-13` rel `|h|` drift), alongside nominal Case 17 re-entry continuation (`127.0 min`).
- [x] **Documentation, Hygiene & Comparison Gallery:** Documented CasADi/JAX AD Jacobians in `README.md`, compiled the 16-item NESC errata catalog in `docs/nesc_errata.md`, upgraded secret scanning to Gitleaks (`gitleaks-action@v3`), and added SimuPy-Flight-style comparison plots (`make simupy-plots`, CI artifacts).
