# Project Roadmap (`plan.md`)

Current baseline (`main`): `CoreRigidBody6DOF` shared base, `RocketPlant6DOF` (14 states), `PassiveSphere6DOF` (13 states), `PassiveBrick6DOF` (13 states), and `OrbitalSpacecraft6DOF` (13 states) compiled via Rumoca 0.11.1 (`c-ode`, `casadi-ode`, `jax-ode`, `rust-fixed-ode`), validated across **37 NASA NESC 2015 check-cases** (`Atmos 01–10`, `Atmos 17` at `8.10 ft` Py / `9.02 ft` C99, and all 26 orbital scenarios `Orbit 02–11`), with `48/48` pytest passing and automated `Makefile` / GitHub Actions CI pipelines.

---

## High Priority

### 1. [x] Refactor `RocketSim.Plant` with Shared Base Model (`extends`) — Completed
- Extracted `CoreRigidBody6DOF` (13 states, full symmetric 3×3 inertia via `Quat.solveSymmetric3x3`), `RigidBodyBase6DOF` (atmospheric base), and `PassiveBodyBase6DOF` (passive drag base).
- Refactored `PassiveSphere6DOF`, `PassiveBrick6DOF`, `RocketPlant6DOF`, and `OrbitalSpacecraft6DOF` to `extends` the shared base models with `0` algebraic loops, all 4 targets compiling, and zero regression.

### 2. [x] Add Missing Environmental Models — Completed
- **Wind models (`RigidBodyBase6DOF`):** Steady NED wind (`Atmos 07`) and 2D altitude wind shear `V_wind(h)` (`Atmos 08`).
- **Gravity & geodesy variants (`Geodesy.mo`, `GravityJ2.mo`, `GravityHarmonics.mo`):** Equal-area spherical Earth (`r_sphere`), selectable `earth_omega`, branch-free `1/r²` / J2 gravitation (`Atmos 04`, `Atmos 05`), and precomputed unnormalized GEM-T1 `4×4` & `8×8` Cunningham harmonics (`Orbit 03A/B`, `Orbit 07A–D`, `Orbit 11`).
- **Brick aerodynamic damping (`PassiveBrick6DOF.mo`):** `brick_aero.dml` rotational damping (`Atmos 03`).
- **Orbital environment:** `EarthOrientation.mo` (IAU-76 precession, top-18 IAU-80 nutation, IAU-82 GMST, IAU-94 GAST; `< 0.22 m` ECEF), `ThirdBodyEphemeris.mo` (analytic Sun + 16-term ELP-2000 Moon), `ThermosphereMET.mo` (Jacchia 1970 / NASA CR-179359 MET with 10-pt GL quadrature & 2500 km cutoff; `0.80–1.13%` median ρ err), and spherical central-body gravity-gradient torque (`Orbit 10A–D`, `Orbit 11`).

### 3. [x] Complete Remaining NESC Check-Cases (Orbital First, No F-16) — Completed
1. **All 26 Orbital Check-Cases:** `Orbit 02`, `03A/B`, `04`, `05A–C`, `06A–D`, `07A–D`, `08A/B`, `09A–D`, `10A–D`, and `11` (Full) validated vs SIM B (`0.000–0.090 m` drag-free/pulse, `1.47 m` escape `06D`, `12.3–38.3 m` MET drag `06B/07C/07D/11`, `~54–159 ms` per 8 h orbit = `181k–529k×` RT).
2. **All 11 Non-Aircraft Atmospheric Check-Cases:** `Atmos 01–10` (`0.000–0.006 ft`, `0.0000–0.0046 deg` Euler vs SIM 04) and `Atmos 17` (`8.10 ft` Py / `9.02 ft` C99 vs SIM 04).

---

## Medium Priority

### 4. Closed-Loop TVC & Optimal Ascent Guidance (CasADi NMPC / LQR)
- Map physical nozzle-gimbal angles `(δ_pitch, δ_yaw)` to body force/moment (`F_ctrl_bx..bz`, `M_ctrl_bx..bz`) with zero extra states (and optional 1st-order actuator lag for robustness studies).
- Use `build/casadi/RocketPlant6DOF_casadi.py` (`use_smooth_aero = 1.0`) to solve an optimal gravity-turn / orbit-insertion ascent trajectory and track it in closed loop.

### 5. 13-State Error-State MEKF Navigation Filter
- Pair the compiled CasADi/JAX state & input Jacobians with simulated strapdown IMU and GNSS measurements.
- Validate filter convergence across max-Q and the discrete `4.623662 m` staging CM kinematic handoff.

### 6. Real-Time HIL Loop (C99 / `rust-fixed-ode` / FMI)
- Wrap the `~759 ns` C99 RHS (or Rumoca's `rust-fixed-ode` / `fmi2` / `fmi3` export) in a paced `1 kHz` real-time loop with UDP/MAVLink/serial I/O to a flight controller, including sensor/actuator delay sweeps.

### 7. Vectorized RL / ML Training Environment (JAX)
- Wrap `build/jax/RocketPlant6DOF_jax.py` (`1.315e5 env-steps/s` CPU, GPU-ready) into a batched `Gymnasium`/JAX environment with wind-shear, mass, and `Isp` domain randomization.

### 8. Toggleable High-Fidelity Rocket Extensions (CI-Protected)
- Add toggleable propellant sloshing pendulum modes, flexible structural bending modes, and throttleable booster-landing retropropulsion while keeping Case 17 locked under `9 ft` in CI.

---

## Very Low Priority

### 9. F-16 Atmospheric Check-Cases (`Atmos 11` – `Atmos 16`)
- Port F-16 multi-dimensional aerodynamic/propulsion lookup tables (`F16_aero.dml`, `F16_prop.dml`) and trim solver.
- Validate subsonic/supersonic trim (`Atmos 11`, `12`), maneuvering flight (`Atmos 13.1–13.4`), North Pole circumnavigation (`Atmos 15`), and Equator/IDL crossing (`Atmos 16`).
