# Chapter 1 — NESC Check-Case Study, Assumptions & Formulation

This document records the technical study of the NASA Engineering and Safety Center (NESC) 2015 Six-Degree-of-Freedom (6-DoF) Flight Simulation Check-cases — primarily **Atmospheric Check-case 17 (Unguided Two-Stage Rocket Launch)**, supported by passive stepping-stone **Atmospheric Cases 1, 2, 6, and 9** — and the resulting minimal-state architecture implemented in Rumoca (Modelica) + external C/Python zero-delay control.

**Primary Sources:**
- NASA/TM-2015-218675, Vol. II (NESC-RP-12-00770): §B.1.6 (Two-stage rocket), §B.2–B.5 (Geodesy, Frames, Gravitation, Atmosphere), §C.1.1/C.1.2/C.1.6/C.1.9/C.1.20 (Initial conditions), §D.1.19 (Case 17 cross-plot discussion).
- Official DAVE-ML model package `two-stage_package.zip` (`twostage_aero.dml`, `twostage_prop.dml`, `twostage_inertia.dml`, `README.html`), `cannonball_*.dml`, and `brick_*.dml`.
- Reference trajectory CSVs: `Atmos_17_sim_04.csv` (event-exact primary reference), `Atmos_17_sim_05.csv` (1 kHz fixed-step), `Atmos_17_sim_06.csv` (different nonlinear inertia approximation), and `Atmos_{01,02,06,09}_sim_*.csv`.

---

## 1. Scenario Definition & Frames

### 1.1 Check-case 17 Environment & Initial Conditions
| Parameter | Value |
|---|---|
| Geodesy | WGS-84 rotating ellipsoid (`a = 6378137.0 m`, `1/f = 298.257223563`, `ω_e = 7.292115e-5 rad/s`) |
| Gravitation | J2 zonal harmonic only (`μ = 3.986004418e14 m³/s²`, `J₂ = 1.082629821313305e-3`) |
| Atmosphere | U.S. Standard Atmosphere 1976 (7 layers, 0–86 km); **density forced to 0 above 86 km** |
| Winds | None (still atmosphere rotating rigidly with Earth) |
| Duration | `200.0 s` |
| Initial geodetic position (CM) | Lat `0.0°`, Lon `0.0°`, Alt `0.0 ft` MSL |
| Initial NED velocity | `[0, 0, -0.32808399] ft/s` = `[0, 0, -0.1] m/s` (`0.1 m/s` upward relative to Earth) |
| Initial 3-2-1 Euler attitude (wrt NED) | Roll `0°`, Pitch `55.22°`, Yaw `90°` (pointing East) |
| Initial angular rate | `[0, 0, 0] deg/s` **relative to the local Earth-fixed NED frame** (errata) |

### 1.2 Coordinate Frames & Conversions
- **ECI (`i`):** Non-rotating Earth-Centered Inertial frame, aligned with ECEF at `t = 0`. Translational and rotational equations of motion are integrated in ECI so gravity requires no frame rotation and there are no Coriolis or centrifugal terms in `v̇_i`.
- **ECEF (`e`):** Rotates eastward about `+Z_i` at constant sidereal rate `ω_e`. Rotation angle is `θ = ω_e · t`, so `r_e = R_z(θ) r_i`.
- **Local NED (`n`):** North-East-Down tangent frame at geodetic `(φ, λ)`.
- **Body (`b`):** Conventional aerospace body axes (`+x` nose forward, `+y` right, `+z` down) centered at the instantaneous Center of Mass (CM). Attitude quaternion `q_ib = [w, x, y, z]` maps body vectors to ECI (`v_i = C_ib v_b`).
- **VRS / MRC:** Vehicle Reference System measured `+x` aft from nose. The Moment Reference Center (MRC) jumps at stage separation.
- **Unit conversions (SI ↔ US customary):** `1 ft = 0.3048 m` (exact), `1 lbf = 4.4482216152605 N` (exact), `1 slug = lbf / ft` (`14.593902937206362 kg`), `T[°R] = 1.8 · T[K]`.

### 1.3 WGS-84 J2 Constant Verification
In the WGS-84 specification, the normalized harmonic coefficient is `C̄₂,₀ = -4.84166774985e-4`, giving:

$$J_2 = -\sqrt{5}\,\bar{C}_{2,0} = 1.082629821313305 \times 10^{-3}$$

Evaluating the equatorial gravitation magnitude at `r = r_e, z = 0` yields:

$$g_{\text{grav}}(r_e, 0) = \frac{\mu}{r_e^2}\left(1 + \frac{3}{2} J_2\right) = 9.81419735327356\;\text{m/s}^2 = 32.1988102141521\;\text{ft/s}^2$$

This matches `Atmos_17_sim_04.csv` (`32.1988102141 ft/s²`) and `Atmos_17_sim_05.csv` (`32.1988102141521 ft/s²`) to 13 significant digits, confirming also that `localGravity_ft_s2` reports pure gravitation (excluding centrifugal relief).

The ECI J2 acceleration equations (NASA Vol. II, Eqs. 29–31) are:

$$\ddot{x} = -\frac{\mu x}{r^3}\left[1 - \frac{3 J_2 r_e^2}{2 r^2}\left(5\frac{z^2}{r^2} - 1\right)\right], \quad
\ddot{y} = -\frac{\mu y}{r^3}\left[1 - \frac{3 J_2 r_e^2}{2 r^2}\left(5\frac{z^2}{r^2} - 1\right)\right], \quad
\ddot{z} = -\frac{\mu z}{r^3}\left[1 - \frac{3 J_2 r_e^2}{2 r^2}\left(5\frac{z^2}{r^2} - 3\right)\right]$$

---

## 2. Two-Stage Rocket Component Audit

### 2.1 Mass Properties (`twostage_inertia.dml`)
| Property | Stage 1 Full | Stage 1 Empty | Stage 2 Full | Stage 2 Empty |
|---|---:|---:|---:|---:|
| Mass `m` (kg) | `314,000.0` | `134,000.0` | `99,000.0` | `19,000.0` |
| `Ixx` (kg·m²) | `353,250.0` | `150,750.0` | `111,375.0` | `21,375.0` |
| `Iyy` (kg·m²) | `33,501,637.473461` | `10,886,636.572139` | `941,063.762626` | `212,384.868421` |
| `Izz` (kg·m²) | `= Iyy` | `= Iyy` | `= Iyy` | `= Iyy` |
| `Ixy, Iyz, Izx` | `0.0` | `0.0` | `0.0` | `0.0` |
| `x_cm` aft of nose (m) | `16.918790` | `9.421642` | `4.797980` | `3.947368` |
| `x_mrc` aft of nose (m) | `16.918790` | `16.918790` | `4.797980` | `4.797980` |

All mass properties interpolate linearly against the remaining stage propellant fraction `f_rem = (m - m_empty) / (m_full - m_empty)`. Because stages burn strictly sequentially, a **single continuous mass state `m`** suffices for the entire vehicle (`314 t → 134 t` when `staged=0`, reset instantaneously to `99 t` at staging, `99 t → 19 t` when `staged=1`).

The body-axis CM offset relative to the MRC (`+FWD`) is `Δx_cg = x_mrc - x_cm ≥ 0`, so the vector from CM to MRC in body axes is `r_mrc/cm = [-Δx_cg, 0, 0]`.

### 2.2 Propulsion (`twostage_prop.dml`)
- Stage 1: `T₁ = 17,000,000 N`, `Isp₁ = 360 s`, `g₀ = 9.8066 m/s²` (exact literal from `.dml`) → `ṁ₁ = 4,815.35107 kg/s`
- Stage 2: `T₂ = 5,000,000 N`, `Isp₂ = 390 s`, `g₀ = 9.8066 m/s²` → `ṁ₂ = 1,307.33470 kg/s`
- Thrust acts along `+x_b` through the CM (`M_thrust = [0, 0, 0]`).
- Derived exact event timeline:
  - Stage 1 burnout: `t_bo1 = 180,000 / ṁ₁ = 37.380452 s`
  - Coast duration: `96.79 s` → Stage separation & S2 ignition: `t_stage = 134.170452 s`
  - Stage 2 burnout: `t_bo2 = t_stage + 80,000 / ṁ₂ = 195.363676 s`
- This agrees with the acceleration jumps in `Atmos_17_sim_04.csv` between `[37.38, 37.39]`, `[134.17, 134.18]`, and `[195.36, 195.37]`.

### 2.3 Aerodynamics (`twostage_aero.dml`)
- Reference geometry: `S_ref = 7.0 m²`, `c̄ = 3.0 m`, `b = 3.0 m`.
- Angles defined in aircraft sense from Earth-relative airspeed in body axes `v_rel_b = [u, v, w]`:
  $$\alpha = \operatorname{atan2}(w, u), \quad \beta = \arcsin(v / V), \quad \alpha_T = \sqrt{\alpha^2 + \beta^2}$$
- 1-D clamped linear lookup tables (no Mach dependence, no rate damping, `C_l = 0`):
  - `ALPHA1 = BETA1 = [-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10] deg`
  - `CL = [-1.6, -1.0, -0.73, -0.49, -0.24, 0, 0.24, 0.49, 0.73, 1.0, 1.6]`
  - `CD(α_T) = [0.48, 0.38, 0.31, 0.25, 0.23, 0.21, 0.23, 0.25, 0.31, 0.38, 0.48]`
  - `CY(β) = [1.6, 1.0, 0.73, 0.49, 0.24, 0, -0.24, -0.49, -0.73, -1.0, -1.6]`
  - `ALPHA2 = BETA2 = [-20, 0, 20] deg`, `Cm(α) = [0.6, 0, -0.6]`, `Cn(β) = [-0.6, 0, 0.6]`
- Force rotation from stability/wind plane to body axes and moment transfer from MRC to CM:
  $$F_{x,b} = \bar{q} S (-C_D \cos\alpha + C_L \sin\alpha), \quad F_{y,b} = \bar{q} S C_Y, \quad F_{z,b} = \bar{q} S (-C_D \sin\alpha - C_L \cos\alpha)$$
  $$M_{\text{cm},b} = \bar{q} S \begin{bmatrix} b C_l \\ \bar{c} C_m \\ b C_n \end{bmatrix} + \begin{bmatrix} -\Delta x_{\text{cg}} \\ 0 \\ 0 \end{bmatrix} \times F_b = M_{\text{mrc},b} + \begin{bmatrix} 0 \\ +\Delta x_{\text{cg}} F_{z,b} \\ -\Delta x_{\text{cg}} F_{y,b} \end{bmatrix}$$
  At `t = 10 s`, this yields `M_y,cm = 555,205.6 ft·lbf` (vs SIM 04 `555,203.5 ft·lbf`), confirming the `+Δx_cg · F_z` transfer sign.

### 2.4 Jet Damping (Analytical Proof Against SIM 04)
The report specifies that the exhaust carries away half (`k_jet = 0.5`) of the angular momentum change due to `J̇`. Starting from Euler's equation for a variable-inertia body:

$$J\dot{\omega}_b + \omega_b \times (J\omega_b) + (1 - k_{\text{jet}})\,\dot{J}\,\omega_b = M_b$$

During Stage 2 burn, the rocket is above 140 km (`ρ = 0`, zero aerodynamic torque, axisymmetric `Iyy = Izz`), so pitch-axis angular dynamics decouple to:

$$I_{yy}\dot{q} + 0.5\,\dot{I}_{yy}\,q = 0 \implies q(t)\,I_{yy}(t)^{0.5} = \text{const} \implies \frac{q_{\text{bo2}}}{q_{\text{ign2}}} = \sqrt{\frac{I_{yy,\text{ign2}}}{I_{yy,\text{bo2}}}}$$

Plugging in the exact Stage 2 inertia endpoints and SIM 04's `q_ign2 = -0.0966689462363 deg/s`:

$$q_{\text{bo2,pred}} = -0.0966689462363 \times \sqrt{\frac{941063.762626}{212384.868421}} = -0.203486\;\text{deg/s}$$

SIM 04 reports **`q_bo2 = -0.203484 deg/s`** — exact match to 5 significant digits (the `2e-6 deg/s` difference is from the small gravity-free inertial coupling / timestamp offset between `t = 134.17` and `195.37`). This unambiguously confirms both the sign and the `1 - k_jet = 0.5` factor.

### 2.5 What Is Included vs Excluded (and Future Hooks)
- **Included:** Rigid-body 6-DoF, variable mass/CM/inertia, staging MRC jump, jet damping (`k_jet = 0.5`), 1-D clamped aero tables, constant axial thrust.
- **Excluded (not in Case 17):** Structural flexibility (bending modes), propellant sloshing, engine/actuator dynamics, aerodynamic Mach scaling, and rotational aero damping (`Cmq = 0`).
- **Control hook (zero extra states):** Ideal delay-free external wrench inputs `F_ctrl_b[3]` and `M_ctrl_b[3]` (default zero in Case 17) allow future GNC/TVC/RCS controllers to command unlimited force/moment without modifying the plant model.

---

## 3. Resolution of Source Discrepancies

| Item | Conflict in NESC Docs | Verified Ground Truth |
|---|---|---|
| `Izz` of Two-Stage Rocket | Website table prints `Izz = Ixx` | `twostage_inertia.dml` defines **`Izz = Iyy`** (axisymmetric cylinder) |
| Initial velocity (Case 17) | `README.html` says `0.1 ft/s` along body `x` | Vol. II IC table & SIM 04/05/06 CSVs use **`v_NED = [0, 0, -0.32808399] ft/s`** (`0.1 m/s` upward) |
| Initial angular rates | Report prose ambiguously says "wrt local frame" / "body axes" | Verified across Cases 1, 2, 6, 9, 17: IC table values are body-axis rates **wrt the Earth-fixed frame**: `ω_b,i = ω_b,ic + C_bn [ω_e cos φ, 0, -ω_e sin φ]` (no transport rate). E.g., Case 17 `q_i = -ω_e = -0.004178074 deg/s`; Case 2 `p_i = 9.995821927 + 0.004178073 = 10.0 deg/s` |
| `localGravity_ft_s2` | Could mean gravitation or gravity | Pure gravitation (no centrifugal term); matches `μ/r² (1 + 1.5 J₂)` = `32.19881021415 ft/s²` |
| Event timing sensitivity | SIM 4 vs SIM 5 vs SIM 6 | SIM 4 (exact events) is primary reference; SIM 5 (1 kHz fixed-step) drifts `21.6 ft` by `t = 200 s`; SIM 6 (nonlinear inertia approx.) drifts `61,000 ft`. External zero-delay root-finding eliminates fixed-step drift. |

---

## 4. Explicit 14-State Quaternion EOM vs `Modelica.Mechanics.MultiBody`

1. **Rumoca 0.11.1 compiler support:** MSL `MultiBody` avoids gimbal lock via an index-3 constraint `‖q‖² = 1` combined with dynamic `StateSelect.prefer` chart switching. Rumoca 0.11.1 does not yet support runtime dynamic quaternion chart switching (its dev-guide `multibody-coverage.md` notes static 3-of-4 projections failing or reflecting past 90°). Explicit 4-state quaternion kinematics with Baumgarte norm stabilization (`q̇ = ½ q ⊗ [0, ω] - k_norm(‖q‖² - 1) q`) is an index-0 ODE that is globally singularity-free — matching CogniPilot's own `Rumoca.RigidBody.RigidBody6DOF`.
2. **Variable-mass rocket dynamics:** MSL `MultiBody.Parts.Body` assumes constant `parameter` mass, fixed CM, and constant inertia tensor. It does not natively express internal mass-expulsion dynamics (`m v̇ = F`), shifting CM relative to MRC, staging jumps, or jet damping `-(1 - k_jet) J̇ ω`.
3. **Minimal states & explicit-ODE codegen:** With pure-expression Modelica functions and `noEvent(...)` guards, Rumoca 0.11.1 compiles `RocketPlant6DOF` cleanly to `c-ode`, `casadi-ode`, `jax-ode`, and `rust-fixed-ode` with **zero residual equations**, **zero algebraic loops**, and **exact 14 states** (`r_i[3], v_i[3], q_ib[4], ω_b[3], m`), compatible with 3-state error MEKF, NMPC, HIL, and batched JAX RL rollouts.
4. **Planetary environment:** MSL `MultiBody.World` only provides uniform or point-mass gravity, not WGS-84 + J2 + 7-layer US76 atmosphere.

---

## 5. Passive Stepping-Stone Cases Summary

| Case | Plant | Initial Position `(lat, lon, alt)` | Initial `v_NED` (ft/s) | Initial `(r, p, y)` (deg) | Initial `ω_b` wrt ECEF (deg/s) | Params | Duration |
|---|---|---|---|---|---|---|---|
| Atmos 1 | `PassiveSphere6DOF` | `(0, 0, 30000 ft)` | `[0, 0, 0]` | `[0, 0, 0]` | `[-0.004178073, 0, 0]` | `1 slug`, `I=3.6 slug·ft²`, `CD=0` | `30 s` |
| Atmos 2 | `PassiveBrick6DOF` | `(0, 0, 30000 ft)` | `[0, 0, 0]` | `[0, 0, 0]` | `[9.995821927, 20, 30]` | `0.155404754 slug`, `CD=0` | `30 s` |
| Atmos 6 | `PassiveSphere6DOF` | `(0, 0, 30000 ft)` | `[0, 0, 0]` | `[0, 0, 0]` | `[-0.004178073, 0, 0]` | `1 slug`, `S=0.1963495 ft²`, `CD=0.1` | `30 s` |
| Atmos 9 | `PassiveSphere6DOF` | `(0, 0, 0 ft)` | `[0, 1000, -1000]` | `[0, 0, 90]` | `[0, 0, 0]` | `1 slug`, `S=0.1963495 ft²`, `CD=0.1` | `30 s` |

*(Note: Case 2 Vol. II Table 26 has a print typo listing altitude `0 ft`; the official `Atmos_02_sim_01.csv` confirms `30,000 ft`, matching prose §C.1.2.)*

---

## 6. Chapter 3 Validation Refinements

Comparing the initial implementation against `Atmos_17_sim_04.csv` identified three additional source-level details that reduced the final `t = 200 s` 3D ECI position difference from **40.08 ft** to **~8.09 ft** (well inside the ~21.8 ft SIM 04–SIM 05 spread):

1. **Propulsion standard gravity (`g₀ = 9.80665 m/s²`):** Although `twostage_prop.dml` writes the truncated literal `9.8066`, vector-projected burnout and staging instants in `Atmos_17_sim_04.csv` (`t_bo1 = 37.380642 s`, `t_stage = 134.170644 s`, `t_bo2 = 195.364140 s`) match standard gravity `9.80665 m/s²` (`37.380642 s`, `134.170642 s`, `195.364138 s`) to ~2 microseconds.
2. **Staging CM kinematic handoff (`Δx_CM = 4.623662 m`):** At stage separation (`PHASE_COAST → PHASE_S2_BURN`), jettisoning empty Stage 1 shifts the tracked vehicle CM forward along `+x_b` from `9.421642 m` to `4.797980 m` aft of nose (`Δx_CM = 4.623662 m = 15.169495 ft`). Applying `r_eci += C_ib Δr_b` and `v_eci += C_ib (ω_b × Δr_b)` in the external controller matches the step in `Atmos_17_sim_04.csv` and `Atmos_17_sim_05.csv` at `t = 134.17 -> 134.18 s`.
3. **86 km telemetry zeroing:** Above `86,000 m`, `Atmos_17_sim_04.csv` zeros not only air density `ρ`, but also reported `T`, `P`, `a`, and `Mach`. Separating internal AD-safe `temperatureRaw` / `pressureRaw` / `speedOfSoundRaw` helpers from the clipped output functions preserves exact SIM 04 telemetry parity with zero divisions by zero in AD.

