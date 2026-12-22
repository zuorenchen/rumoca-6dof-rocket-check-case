# Project Roadmap (`plan.md`)

Current baseline (`main`): `RocketPlant6DOF` (14 states), `PassiveSphere6DOF` (13 states), and `PassiveBrick6DOF` (13 states) compiled via Rumoca 0.11.1 (`c-ode`, `casadi-ode`, `jax-ode`, `rust-fixed-ode`), validated against NASA NESC Atmospheric Check-cases 1, 2, 6, 9, and 17 (`8.09 ft` Py / `9.02 ft` C99 vs SIM 04 at `t = 200 s`), with automated `Makefile` and GitHub Actions CI pipelines.

---

## High Priority

### 1. Refactor `RocketSim.Plant` with Shared Base Model (`extends`)
- Extract common parameters (`r_start`, `v_start`, `q_start`, `omega_start`, `qnorm_gain`), 13-state rigid-body EOMs (`r_eci`, `v_eci`, `q_ib`, `omega_b`), geodesy/atmosphere/gravity calls, and standard telemetry outputs (`r_ecef`, `v_ned`, `lat_deg`, `lon_deg`, `alt_m`, `local_grav_m_s2`, `euler_rpy_deg`, `T_K`, `P_Pa`, `rho_kg_m3`, `a_sound_m_s`, `tas_m_s`, `mach`, `qbar_Pa`) into a shared `partial model` (e.g., `RocketSim.Plant.RigidBodyBase6DOF`).
- Refactor `PassiveSphere6DOF`, `PassiveBrick6DOF`, and `RocketPlant6DOF` (plus future orbital vehicles) to `extends` the shared base model, keeping only vehicle-specific mass/inertia/aero/thrust equations in each leaf plant.
- Verify Rumoca 0.11.1 `extends` flattening preserves exact state counts (`13` / `14`), `0` algebraic loops, and all 4 codegen targets (`c-ode`, `casadi-ode`, `jax-ode`, `rust-fixed-ode`), with zero regression on existing NESC tests.

### 2. Add Missing Environmental Models
- **Wind models (`RocketSim.Environment.Wind`):**
  - Steady wind vector in NED (`Atmos 07`) and altitude-varying 2D wind shear `V_wind(h)` (`Atmos 08`), injected into `airRelativeVelocityECI` cleanly without extra states.
- **Gravity & geodesy variants:**
  - Spherical non-rotating and rotating Earth models + inverse-square `1/r²` gravitation (`Atmos 04`, `Atmos 05`, `Orbit 02`).
  - Higher-order spherical harmonic gravitation (`4×4` and `8×8` EGM96/WGS-84) in ECEF rotated back to ECI (`Orbit 03A/B`, `Orbit 07A–D`).
- **Orbital environment:**
  - Full ECI↔ECEF RNP (rotation, nutation, precession) transformation for orbital check-cases.
  - Third-body solar/lunar gravitational perturbations (`Orbit 04`, `Orbit 07A–D`).
  - Upper-atmosphere thermospheric density models (MET / Jacchia-style minimal/mean/maximal solar activity for `Orbit 05A–C`, `Orbit 06B`, `Orbit 07C/D`, `Orbit FULL`).
  - Gravity-gradient torque model for elongated orbital bodies (`Orbit 10A–D`).

### 3. Complete Remaining NESC Check-Cases (Orbital First)
1. **Orbital Check-Cases (Priority 1):**
   - `Orbit 02` (ISS orbit propagation), `Orbit 03A/B` (`4×4` and `8×8` gravity), `Orbit 04` (planet ephemeris / 3rd-body), `Orbit 05A–C` (orbital atmosphere), `Orbit 06A–D` (sphere drag & cylinder maneuvers), `Orbit 07A–D` (combined translational), `Orbit 08A–B` & `09A–D` (ISS torque-free & torqued rotation), `Orbit 10A–D` (gravity-gradient cylinder), and `Orbit FULL` (all effects).
2. **Remaining Non-Aircraft Atmospheric Check-Cases (Priority 2):**
   - `Atmos 03` (brick with rotational aerodynamic damping), `Atmos 04` & `Atmos 05` (spherical Earth variants), `Atmos 07` & `Atmos 08` (steady wind & wind shear), and `Atmos 10` (northward cannonball / Coriolis).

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
