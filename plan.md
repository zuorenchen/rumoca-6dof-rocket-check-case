# Project Roadmap (`plan.md`)

**Current baseline (`main`, CI green):**
- **Models & Codegen:** Shared `CoreRigidBody6DOF` → `EarthAtmosphereBase6DOF` → `RigidBodyBase6DOF` / `PassiveBodyBase6DOF` hierarchy powering `RocketPlant6DOF` (14 states default; 25 states compiled with `enable_tvc/imu/gps = true` for `RocketModel.Hardware.{TVCActuator,IMUSensor,GPSSensor}`), `PassiveSphere6DOF` (13), `PassiveBrick6DOF` (13), `OrbitalSpacecraft6DOF` (13), `RocketPyPlant6DOF` (13), and `StrapdownINS` (16 states, 6 inputs) compiled via Rumoca `0.11.1` to `c-ode`, `casadi-ode`, `jax-ode`, and `rust-fixed-ode` with `0` algebraic loops and verified CasADi/JAX AD Jacobians.
- **Validation:** **37 NASA NESC 2015 check-cases** passing (`Atmos 01–10` at `0.000–0.006 ft`, `Atmos 17` at `8.10 ft` Py / `9.02 ft` C99 vs SIM 04, and all 26 orbital cases `Orbit 02–11` vs SIM B), with all 16 discovered NESC doc/dataset discrepancies cataloged in [`docs/nesc_errata.md`](docs/nesc_errata.md).
- **CI & Artifacts:** Gitleaks (`gitleaks-action@v3`) + internal path hygiene, **422 SimuPy-Flight-style comparison plots** (`validation/simupy_plots.py`, reusing vendored `third_party/simupy_flight/nesc_testcase_helper.py`), GitHub Pages dashboard (`validation/pages/`), and 8 h two-stage rocket ascent-to-orbit verification (open-loop and closed-loop GNC) uploaded in `rumoca-6dof-artifacts`.

---

## Next Steps (Medium Priority)

### 1. Real-Time HIL Loop (C99 / `rust-fixed-ode` / FMI)
- Wrap the `~767 ns` C99 RHS (or Rumoca's `rust-fixed-ode` / `fmi2` / `fmi3` export) in a paced `1 kHz` real-time loop with UDP/MAVLink/serial I/O to a flight controller, including sensor/actuator delay sweeps.

### 2. Vectorized RL / ML Training Environment (JAX)
- Wrap `build/jax/RocketPlant6DOF_jax.py` (`1.370 × 10⁵ env-steps/s` CPU, GPU-ready) into a batched `Gymnasium`/JAX environment with wind-shear, mass, and `Isp` domain randomization.

### 3. Toggleable High-Fidelity Rocket Extensions (CI-Protected)
- Extend the 25-state `RocketPlant6DOF` (`enable_tvc/imu/gps = true`) with toggleable propellant sloshing pendulum modes, flexible structural bending modes, and throttleable booster-landing retropropulsion while keeping the 14-state `RocketPlant6DOF` Case 17 build locked under `9 ft` in CI.

---

## Low Priority: TwoStageLV Flex/Slosh Follow-ups
- Slosh unit tests: pendulum frequency vs Dodge (<0.5 %) and damping log-decrement.
- Zero-g free-float momentum conservation (1e-10) and empty-tank smoothness / finite Jacobians.
- Flex `f1(m)`/`f2(m)` scheduling and IMU coupling tests; 4-way ablation test (rigid / +slosh / +flex / +both).
- Dispersion robustness: TwoStageLV ascent currently fails at ±15 m/s wind and ±1° pad tilt (no apogee-trim feedback; naive trim made nominal worse). Re-tune kick/Max-Q throttle or add better S1 pitch law; add crosswind/tilt tests.

---

## Very Low Priority

### 4. F-16 Atmospheric Check-Cases (`Atmos 11` – `Atmos 16`)
- Port F-16 multi-dimensional aerodynamic/propulsion lookup tables (`F16_aero.dml`, `F16_prop.dml`) and trim solver.
- Validate subsonic/supersonic trim (`Atmos 11`, `12`), maneuvering flight (`Atmos 13.1–13.4`), North Pole circumnavigation (`Atmos 15`), and Equator/IDL crossing (`Atmos 16`).
