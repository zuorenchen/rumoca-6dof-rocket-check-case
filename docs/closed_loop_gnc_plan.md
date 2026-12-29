# Closed-Loop GNC, TVC Actuator & Sensor Suite Implementation Plan

This document specifies the design and implementation plan for adding closed-loop Guidance, Navigation, and Control (GNC), a dynamic TVC nozzle actuator, and parameterized IMU/GPS sensor models to the two-stage solid-rocket ascent-to-orbit simulation (`python/run_ascent_to_orbit.py`), covering items **1** and **2** of [`plan.md`](../plan.md).

**Scope & regression boundary:**
- `modelica/RocketSim/Plant/RocketPlant6DOF.mo`, `python/controller.py`, `sim/run_case17.c`, and all 37 NASA NESC 2015 check-cases remain **100% unmodified**.
- Navigation supports selectable **`mekf`** (Error-State Multiplicative EKF) and **`ukf`** (Manifold Unscented Kalman Filter / USQUE) filters via a single parameter (`nav_filter`), both driven **directly by Rumoca-compiled Modelica ODE and CasADi/JAX AD Jacobians** (zero hand-coded EOMs or Jacobians).
- Sensors are standardized exclusively on **`LN200S`** (Northrop Grumman LN-200S space-grade FOG IMU) and **`TR2S_LEO_LV`** (Javad TR-2S LEO space-grade launch-vehicle GNSS receiver).

---

## 1. Circular-Orbit Feasibility Analysis (2-Stage Solid Rocket, TVC Only)

**Conclusion:** **Yes — this two-stage solid rocket can reach a near-circular LEO (`~365–375 km`, `e < 0.005`) using TVC alone**, even with fixed solid-motor burn durations, no throttling, no early cutoff, and no coast-phase RCS.

### 1.1 Exact Vehicle Budget

Derived directly from `modelica/RocketSim/Vehicle/Propulsion.mo`, `modelica/RocketSim/Vehicle/MassProperties.mo`, and `reference/models/two-stage/two-stage_package/twostage_inertia.dml`:

| Parameter | Stage 1 (S1) | Stage 2 (S2) | Notes |
|---|---:|---:|---|
| Mass (`full → empty`) | `314,000 → 134,000 kg` | `99,000 → 19,000 kg` | Drops `35,000 kg` spent S1 at staging |
| CM shift at staging | `9.421642 m` (S1 empty) | `4.797980 m` (S2 full) | Discrete `+4.623662 m` forward CM jump |
| Thrust / `I_sp` | `17.0 MN` / `360 s` | `5.0 MN` / `390 s` | Constant solid thrust, no cutoff |
| Mass flow rate | `4,815.35 kg/s` | `1,307.34 kg/s` | From `Propulsion.mo` (`g0_prop = 9.80665 m/s²`) |
| Burn duration | `37.381 s` | `61.193 s` | Fixed by propellant grain mass |
| Ideal ΔV | `3,006.3 m/s` | `6,313.2 m/s` | Total `9,319.5 m/s` + `465.1 m/s` equatorial Earth rotation |
| Axial acceleration | `5.52 g → 12.94 g` | `5.15 g → 26.83 g` | Peak `26.83 g` drives IMU full-scale requirement |
| Deduced cylinder geometry (`R = 1.500 m`) | Spans `[10.0, 35.0] m` aft of nose | Spans `[0.0, 10.0] m` aft of nose | Exact match to `twostage_inertia.dml` `I_xx`, `I_yy`, `x_cg` |
| Nozzle pivot `x_noz` (VRS, +aft) | `35.0 m` | `10.0 m` | Aft end of each stage |
| TVC lever arm `L_tvc = x_noz - x_cm` | `18.081 → 25.578 m` | `5.202 → 6.053 m` | Grows as propellant burns forward |
| TVC effectiveness `μ_δ = T · L_tvc / I_yy` | `9.17 → 39.94 rad/s²/rad` | `27.64 → 142.76 rad/s²/rad` | `15.6×` variation across ascent |
| Max angular accel at `δ = 15°` | `137.6 → 599.1 deg/s²` | `414.6 → 2,141.4 deg/s²` | High control authority throughout flight |

### 1.2 Energy-Matched Circular-Orbit Reachability

Open-loop ballistic sweeps on `RocketPlant6DOF` establish the energy crossover between sub-circular, circular, and super-synchronous trajectories:

- **Open-loop `54.0°` baseline (too shallow):** S1 coasts to `163.1 km` apogee with `2,639.5 m/s` horizontal velocity; adding S2's `6,313.2 m/s` overshoots circular speed (`7,806.2 m/s`) by `+1,146.5 m/s`, producing a highly eccentric `149 × 6,042 km` orbit (`e = 0.311`).
- **Energy-matched loft (`~76.0°–76.8°` effective gravity turn, `~240 s` coast):** S1 coasts to `~370–375 km` apogee with `~1,380 m/s` horizontal velocity (`v_circ ≈ 7,685 m/s`). Igniting S2 `~39–41 s` before apogee (matching the mass-weighted burn centroid `J / L ≈ 39.7 s`) crosses directly through `e = 0`:
  - `76.0°` effective pitchover, `239.3 s` coast → `349.2 × 513.5 km` (`e = 0.012`, burnout near perigee)
  - `77.0°` effective pitchover, `238.6 s` coast → `264.3 × 386.5 km` (`e = 0.009`, burnout near apogee)
- **Dispersion & altitude margin via GEMS:** Adding **General Energy Management Steering (GEMS)** — a symmetric out-of-plane yaw weave `±ψ_gems` during S2 burn that cancels net inclination change — bleeds off excess solid-motor ΔV via cosine loss `cos(ψ_gems)` whenever S1 exits slightly fast or a lower circular target (`300–360 km`) is commanded.

### 1.3 Physical Limitations (Explicitly Documented)

1. **Zero roll torque:** A single gimbaled nozzle produces `M_ctrl_bx = 0`; because the plant is axisymmetric (`I_yy = I_zz`, `M_aero_x = 0`), roll angle stays near zero throughout ascent.
2. **No coast-phase RCS:** Attitude is uncontrolled during the `~240 s` ballistic coast. This is mitigated by S1 pre-burnout rate nulling (`ω_b → 0`) and fast `< 2 s` vacuum reorientation at S2 ignition (`414.6 deg/s²` authority at `±15°`).
3. **Circular altitude ceiling `~380–400 km`:** Even a nearly vertical (`89.5°`) S1 launch caps coast apogee at `415.3 km`, so higher circular orbits require a restartable upper stage / third burn.

---

## 2. System Architecture & Planned File Layout

```mermaid
flowchart LR
  subgraph TRUTH["Truth Plant & Hardware Models (python/gnc_hardware.py + build/librocket_plant.so)"]
    PLANT["RocketPlant6DOF\n(14 states, unmodified C99)"]
    ACT["TVCActuator\n(5 Hz 1st-order LPF, ±15° cone, L_tvc(m))"]
    IMU["IMUModel\n(LN200S + lever arm r_imu_vrs)"]
    GPS["GPSModel\n(TR2S_LEO_LV + lever arm r_gps_vrs)"]
    ACT -- "F_ctrl_b[3], M_ctrl_b[3]" --> PLANT
    PLANT -- "x(14), dx(14), F_tot_b, m" --> IMU
    PLANT -- "r_eci, v_eci, q_ib, omega_b, m" --> GPS
  end

  subgraph RUMOCA["Rumoca Navigation Model (modelica/RocketSim/Navigation/StrapdownINS.mo)"]
    INSC["c-ode: libins_plant.so\n(rhs + refresh_algebraics)"]
    INSAD["casadi-ode / jax-ode:\nStrapdownINS_casadi.py / _jax.py\n(AD Phi_15, Gamma_15, H_6x15)"]
  end

  subgraph FSW["Flight Software (python/gnc_controller.py)"]
    NAV["N: Selectable Filter\nnav_filter = 'mekf' | 'ukf'"]
    GUID["G: AscentGuidance\n(S1 Turn -> Coast Trigger -> S2 PEG + GEMS)"]
    CTRL["C: TVCAttitudeController\n(Gain-Scheduled 2-Axis Pointing)"]
    NAV -- "r_hat, v_hat, q_hat, omega_hat, m_hat" --> GUID
    NAV -- "q_hat, omega_hat" --> CTRL
    GUID -- "u_T_cmd, stage flags" --> CTRL
  end

  IMU -- "f_meas_b, omega_meas_b (200 Hz)" --> NAV
  GPS -- "r_gps_eci, v_gps_eci (5 Hz)" --> NAV
  INSC -. "ODE / GPS h(x)" .-> NAV
  INSAD -. "AD Jacobians / vmap" .-> NAV
  CTRL -- "delta_y_cmd, delta_z_cmd, stage cmds (100 Hz)" --> ACT
```

### Planned Files

| Path | Action | Purpose |
|---|---|---|
| `modelica/RocketSim/Navigation/package.mo` | **New** | Package declaration for navigation Modelica models. |
| `modelica/RocketSim/Navigation/StrapdownINS.mo` | **New** | 16-state IMU-origin strapdown INS + GPS lever-arm measurement model compiled by Rumoca to `c-ode`, `casadi-ode`, `jax-ode`, and `rust-fixed-ode` (0 algebraic loops). |
| `python/build_plants.py` | **Modify** | Register `"ins"` → `RocketSim.Navigation.StrapdownINS` so `make plants` emits `libins_plant.so`, `StrapdownINS_casadi.py`, and `StrapdownINS_jax.py`; optionally generate C-compiled CasADi MEKF Jacobian library `build/libins_mekf_jac.so`. |
| `python/c_plant_wrapper.py` | **Modify** | Add `"ins": "RocketSim_Navigation_StrapdownINS"` to `PLANT_PREFIXES`. |
| `python/gnc_hardware.py` | **New** | Truth-side `TVCActuatorSpec`, `TVCActuator`, `IMUSpec` (`LN200S`), `IMUModel`, `GPSSpec` (`TR2S_LEO_LV`), and `GPSModel` (no controller logic). |
| `python/gnc_controller.py` | **New** | Self-contained flight software (`AscentGNCController`) containing **N** (`ErrorStateMEKF`, `ManifoldUKF`, selectable via `nav_filter: Literal["mekf", "ukf"] = "mekf"`), **G** (`AscentGuidance`), and **C** (`TVCAttitudeController`). Accepts only `(t, imu_reading, gps_reading)` and returns `TVCCommand`. |
| `python/run_ascent_to_orbit.py` | **Modify** | Add closed-loop GNC circular-orbit runner + `--nav-filter {mekf,ukf,both}` CLI option, retaining nominal Case 17 and open-loop orbital baseline for comparison. |
| `python/build_pages.py` | **Modify** | Update Section 7 table and plots with closed-loop circular-orbit metrics, TVC peak deflection, and MEKF vs UKF navigation RMSE. |
| `tests/test_codegen_and_ad.py` | **Modify** | Add `StrapdownINS` codegen check (16 states, 6 inputs, 0 algebraic loops) and AD Jacobian verification against finite differences. |
| `tests/test_ascent_to_orbit.py` | **Modify** | Retain existing open-loop tests; add unit tests for TVC actuator, IMU/GPS lever-arm physics & staging continuity, MEKF & UKF filter convergence, and closed-loop circular-orbit insertion. |
| `plan.md` | **Modify (upon implementation)** | Update roadmap items 1 and 2 to record completion. |

---

## 3. TVC Actuator Model (`python/gnc_hardware.py`)

### 3.1 Actuator Dynamics (`5 Hz` LPF, `±15°` Max Gimbal on Both Stages)

- Continuous 2-state gimbal vector `δ = [δ_y, δ_z]` with cutoff frequency `f_c = 5.0 Hz` (`ω_act = 2π · 5.0 = 31.4159 rad/s`, time constant `τ = 31.83 ms`) and deflection limit `δ_max = 15.0°` (`0.26180 rad`) on both S1 and S2:
  1. **Circular cone saturation** (with optional per-axis box-clamp flag): if $\sqrt{\delta_{y,\text{cmd}}^2 + \delta_{z,\text{cmd}}^2} > \delta_{\max}$, scale both commands proportionally onto the `15°` cone.
  2. **First-order low-pass filter ODE** integrated synchronously with the plant (exact exponential step or RK4 substep):
     $$\dot{\delta}_y = \omega_{\text{act}}\left(\delta_{y,\text{cmd}}^{\text{sat}} - \delta_y\right), \qquad \dot{\delta}_z = \omega_{\text{act}}\left(\delta_{z,\text{cmd}}^{\text{sat}} - \delta_z\right)$$
  3. Achieved angles are clamped to the `15°` hard stop and reset to `(0.0, 0.0)` at stage separation.

### 3.2 Exact Wrench Injection into Unmodified `RocketPlant6DOF`

In the aerospace body frame (`+X` forward, `+Y` right, `+Z` down) with nose-referenced stations `x_noz_s1 = 35.0 m`, `x_noz_s2 = 10.0 m`:
- CM-to-nozzle vector: $\mathbf{r}_{\text{noz/cm}}^b = [-L_{\text{tvc}}(m, \text{staged}),\, 0,\, 0]^T$ where $L_{\text{tvc}} = x_{\text{noz}} - x_{\text{cm,vrs}}(m, \text{staged}) > 0$.
- Gimbaled thrust vector (exact magnitude $\Vert\mathbf{F}_T^b\Vert = T$):
  $$\mathbf{F}_T^b = T \begin{bmatrix} \cos\delta_y \cos\delta_z \\ -\cos\delta_y \sin\delta_z \\ \sin\delta_y \end{bmatrix}$$
- Incremental control wrench sent to `RocketPlant6DOF` (subtracting the plant's built-in axial `+T` along `+X_b`):
  - $F_{\text{ctrl},x} = T(\cos\delta_y \cos\delta_z - 1)$ *(exact cosine thrust loss)*
  - $F_{\text{ctrl},y} = -T \cos\delta_y \sin\delta_z$
  - $F_{\text{ctrl},z} = +T \sin\delta_y$
  - $M_{\text{ctrl},x} = 0$ *(single nozzle, zero roll torque)*
  - $M_{\text{ctrl},y} = +L_{\text{tvc}} F_{\text{ctrl},z} = +L_{\text{tvc}} T \sin\delta_y$ *(positive $\delta_y$ → nose-up $+M_y$)*
  - $M_{\text{ctrl},z} = -L_{\text{tvc}} F_{\text{ctrl},y} = +L_{\text{tvc}} T \cos\delta_y \sin\delta_z$ *(positive $\delta_z$ → nose-right $+M_z$)*
- **Physical solid-grain burnout enforcement:** Because `Propulsion.mo` does not internally clamp thrust at `m <= m_empty`, the truth harness physically zeroes thrust (`stage1_cmd = 0` at `m <= 134,000 kg`, `stage2_cmd = 0` at `m <= 19,000 kg`) at the exact burnout substep independently of the flight computer, while the flight computer detects burnout purely from IMU axial specific force.

---

## 4. Sensor Models (`LN200S` IMU & `TR2S_LEO_LV` GPS)

### 4.1 Parameterized Installation Position & Lever-Arm Physics

Both `IMUModel` and `GPSModel` accept a Vehicle Reference System (VRS) mounting position parameter `pos_vrs_m = (x_aft, y_right, z_down)` `[m]` (plus an optional mounting misalignment DCM `C_bs`, default identity) so sensors remain bolted to the Stage 2 avionics ring across both stages:

- **Default IMU mount:** `pos_imu_vrs = (1.5, 0.0, 0.0) m` — lever arm `+15.42 m` forward of CM at liftoff, `+7.92 m` at S1 burnout, `+3.30 m` at S2 ignition, `+2.45 m` at S2 burnout.
- **Default GPS antenna mount:** `pos_gps_vrs = (1.0, 0.0, -1.5) m` — zenith-side upper hull ring (`R = 1.500 m`).

Instantaneous CM-to-sensor vector in body coordinates:
$$\mathbf{r}_{s/\text{cm}}^b(m, \text{staged}) = \begin{bmatrix} x_{\text{cm,vrs}}(m, \text{staged}) - x_{s,\text{vrs}} \\ y_{s,\text{vrs}} \\ z_{s,\text{vrs}} \end{bmatrix}$$

- **True IMU specific force** (from plant `F_tot_b / m` and angular acceleration $\dot{\boldsymbol{\omega}}_b = \text{dx}[10:13]$ evaluated by `librocket_plant.so`, **excluding** gravitation):
  $$\mathbf{f}_{\text{imu,true}}^b = \frac{\mathbf{F}_{\text{tot}}^b}{m} + \dot{\boldsymbol{\omega}}_b \times \mathbf{r}_{\text{imu/cm}}^b + \boldsymbol{\omega}_b \times \left(\boldsymbol{\omega}_b \times \mathbf{r}_{\text{imu/cm}}^b\right)$$
  *(At liftoff with a `15.4 m` lever arm and `1 rad/s²` TVC slew, tangential acceleration injects `~1.6 g` lateral specific force at the IMU.)*
- **True GPS antenna ECI position and velocity:**
  $$\mathbf{r}_{\text{gps,true}}^{\text{eci}} = \mathbf{r}_{\text{cm}}^{\text{eci}} + C_{ib}\,\mathbf{r}_{\text{gps/cm}}^b, \qquad \mathbf{v}_{\text{gps,true}}^{\text{eci}} = \mathbf{v}_{\text{cm}}^{\text{eci}} + C_{ib}\left(\boldsymbol{\omega}_b \times \mathbf{r}_{\text{gps/cm}}^b\right)$$
  *(Across staging, CM jumps `+4.623662 m` forward while $\mathbf{r}_{s/\text{cm}}^b$ shifts `-4.623662 m`, so the physical IMU and GPS ECI positions and velocities are **exact to `0.0 m` continuous across staging**.)*

### 4.2 `LN200S` IMU Specification (Northrop Grumman LN-200S Space-Grade FOG IMU)

| Parameter | Value | Model Implementation |
|---|---|---|
| Full-scale range | `±1000 °/s` gyro, **`±40 g`** accel | Hard saturation (`±40 g` clears `26.83 g` S2 burnout with margin) |
| Sampling rate | `400 Hz` native (`200 Hz` sim loop) | Discrete white noise scaled by $\sqrt{f_{\text{imu}}}$ |
| Gyro ARW | `0.07 °/√hr` (`2.036 × 10⁻⁵ rad/s/√Hz`) | Additive zero-mean white Gaussian noise |
| Gyro bias repeatability | `1.0 °/hr` (`1σ`) | Turn-on constant $\mathbf{b}_{g0} \sim \mathcal{N}(0, \sigma_{bg0}^2)$ |
| Gyro in-run bias drift | First-order Gauss-Markov (`τ = 3600 s`) | Driven by discrete process noise matching bias instability |
| Gyro scale factor / misalignment | `100 ppm` (`1σ`) / `0.1 mrad` (`1σ`) | Fixed per-run upper/off-diagonal calibration matrix |
| Accel VRW / noise density | `35 µg/√Hz` (`3.432 × 10⁻⁴ m/s²/√Hz`) | Additive zero-mean white Gaussian noise |
| Accel bias repeatability | `300 µg` (`1σ`) | Turn-on constant $\mathbf{b}_{a0} \sim \mathcal{N}(0, \sigma_{ba0}^2)$ |
| Accel in-run bias drift | First-order Gauss-Markov (`τ = 3600 s`) | Driven by discrete process noise matching bias instability |
| Accel scale factor / misalignment | `300 ppm` (`1σ`) / `0.1 mrad` (`1σ`) | Fixed per-run calibration matrix |
| Reproducibility | Explicit `seed: int` | Deterministic `numpy.random.Generator` |

### 4.3 `TR2S_LEO_LV` GPS Specification (Javad TR-2S LEO Space-Grade GNSS Receiver)

Reference space-hardened receiver profile (`25 krad` TID radiation tolerance, MIL-STD-810G launch dynamics, standalone LEO PVT):

| Parameter | Value | Model Implementation |
|---|---|---|
| Update rate | `5 Hz` (configurable `1–10 Hz`) | Synchronous trigger yielding `(r_gps_eci, v_gps_eci, valid)` |
| Position white noise | `1.5 m` (`1σ`/axis, `~2.6 m` 3D RMS) | Independent Gaussian noise per ECI axis |
| Position correlated bias | `1.0 m` (`1σ`, `τ = 60 s`) | First-order Gauss-Markov (ionosphere / ephemeris drift) |
| Velocity white noise | `0.05 m/s` (`1σ`/axis) | Independent Gaussian noise per ECI axis |
| Optional impairments | `latency_s = 0.0`, `blackout_windows = ()` | Supports delayed-fix and pure-INS outage studies |

---

## 5. Navigation Subsystem (N) — Selectable `MEKF` / `UKF` Using Rumoca ODE & AD Jacobians

### 5.1 Dedicated Rumoca Model: `modelica/RocketSim/Navigation/StrapdownINS.mo`

Rather than plugging `RocketPlant6DOF.mo` into the filter (which would leak plant assumptions about aerodynamics, wind, and thrust dispersion into navigation), navigation uses a dedicated **Rumoca-compiled Modelica strapdown INS + GPS observation model** reusing `RocketSim.Constants`, `RocketSim.Math.Quat`, and `RocketSim.Environment.GravityJ2`. This keeps WGS-84 J2 gravity, quaternion kinematics, and lever-arm observation equations in a **single Modelica source of truth** compiled to `c-ode`, `casadi-ode`, `jax-ode`, and `rust-fixed-ode` with zero hand-coded EOMs or Jacobians.

**Why IMU-origin mechanization?**
1. Strapdown propagation consumes IMU measurements $(\tilde{\mathbf{f}}_{\text{imu}}^b - \hat{\mathbf{b}}_a)$ and $(\tilde{\boldsymbol{\omega}}^b - \hat{\mathbf{b}}_g)$ directly — **no noisy $\dot{\boldsymbol{\omega}}_b$ estimation or moving-CM compensation** inside propagation.
2. The GPS-to-IMU lever arm $\Delta\mathbf{r}_{\text{gps/imu}}^b = [x_{\text{imu,vrs}} - x_{\text{gps,vrs}},\; y_{\text{gps,vrs}} - y_{\text{imu,vrs}},\; z_{\text{gps,vrs}} - z_{\text{imu,vrs}}]^T$ is a **fixed structural constant**, invariant to propellant burn and stage separation.
3. The filter state is **100% continuous across the `4.623662 m` staging CM jump** (zero innovation spike); only the downstream CM readout shifts $\hat{\mathbf{r}}_{\text{cm}} = \hat{\mathbf{r}}_{\text{imu}} - \hat{C}_{ib}\,\mathbf{r}_{\text{imu/cm}}^b(\hat{m}, \text{staged})$.

**Interface specification (`16` states, `6` scalarized inputs, `0` algebraic loops):**
- **States (`16`):** `r_imu_eci[3]`, `v_imu_eci[3]`, `q_ib[4]`, `b_g[3]`, `b_a[3]`
- **Inputs (`6`):** `f_imu_bx`, `f_imu_by`, `f_imu_bz`, `omega_imu_bx`, `omega_imu_by`, `omega_imu_bz`
- **Parameters:** `gravity_j2_scale = 1.0`, `inv_tau_bg = 1.0 / 3600.0`, `inv_tau_ba = 1.0 / 3600.0`, `qnorm_gain = 0.0`, `r_gps_wrt_imu_b[3]` (plus initial state start parameters)
- **Outputs:** `r_gps_eci[3]`, `v_gps_eci[3]` (evaluated directly via Rumoca `c-ode` `refresh_algebraics`)

**Core Modelica equations (reusing existing packages):**
```modelica
equation
  omega_corr = {omega_imu_bx - b_g[1], omega_imu_by - b_g[2], omega_imu_bz - b_g[3]};
  f_corr_b   = {f_imu_bx - b_a[1],     f_imu_by - b_a[2],     f_imu_bz - b_a[3]};

  C_ib  = Quat.toDCM(q_ib);
  g_eci = GravityJ2.accelECIModal(r_imu_eci, Constants.mu, gravity_j2_scale);

  // IMU-origin strapdown mechanization
  der(r_imu_eci) = v_imu_eci;
  der(v_imu_eci) = C_ib * f_corr_b + g_eci;
  der(q_ib)      = Quat.kinematics(q_ib, omega_corr, qnorm_gain);
  der(b_g)       = -inv_tau_bg * b_g;
  der(b_a)       = -inv_tau_ba * b_a;

  // GPS antenna observation model (fixed structural lever arm)
  r_gps_eci = r_imu_eci + C_ib * r_gps_wrt_imu_b;
  v_gps_eci = v_imu_eci + C_ib * {
    omega_corr[2] * r_gps_wrt_imu_b[3] - omega_corr[3] * r_gps_wrt_imu_b[2],
    omega_corr[3] * r_gps_wrt_imu_b[1] - omega_corr[1] * r_gps_wrt_imu_b[3],
    omega_corr[1] * r_gps_wrt_imu_b[2] - omega_corr[2] * r_gps_wrt_imu_b[1]
  };
```

### 5.2 Shared Manifold Operators (`python/gnc_controller.py`)

Both filters operate on the same nominal state $\hat{x} \in \mathbb{R}^3 \times \mathbb{R}^3 \times SO(3) \times \mathbb{R}^6$ (`16` scalars) and minimal tangent-space error vector $\delta\mathbf{x} = [\delta\mathbf{r},\, \delta\mathbf{v},\, \delta\boldsymbol{\theta},\, \delta\mathbf{b}_g,\, \delta\mathbf{b}_a]^T \in \mathbb{R}^{15}$:
- **Retraction ($\hat{x} \boxplus \delta\mathbf{x}$):** additive on $\mathbf{r}, \mathbf{v}, \mathbf{b}_g, \mathbf{b}_a$, and right-multiplicative on $SO(3)$: $\hat{q}_{ib} \leftarrow \text{norm}(\hat{q}_{ib} \otimes \exp(\frac{1}{2}\delta\boldsymbol{\theta}))$.
- **Inverse retraction ($x_1 \boxminus x_2$):** additive difference on $\mathbf{r}, \mathbf{v}, \mathbf{b}_g, \mathbf{b}_a$, and $\delta\boldsymbol{\theta} = 2\,\text{Log}(\hat{q}_2^{-1} \otimes \hat{q}_1)$ (with sign-flip guard so $q_w \ge 0$).

Both filter classes implement an identical interface (`predict(t, dt, imu)`, `update_gps(t, gps)`, `cm_state(m_hat, staged)`) so `AscentGNCController(nav_filter="mekf" | "ukf")` swaps filters with a single parameter.

### 5.3 `nav_filter = "mekf"` (`ErrorStateMEKF`)

- **Nominal propagation (`200 Hz`):** RK2/RK4 step $\Psi_{\Delta t}^{\text{Rumoca}}(\hat{x}_k, u_k)$ calling Rumoca's compiled `build/libins_plant.so` (`StrapdownINS` C99 `derivative_rhs`), followed by unit-quaternion normalization.
- **Exact AD discrete transition & noise Jacobians (`Φ_15`, `Γ_15`):** Built automatically via **CasADi AD directly on Rumoca's `build/casadi/StrapdownINS_casadi.py` `rhs`** using the manifold composition:
  $$\mathbf{e}(\delta\mathbf{x}_k, \mathbf{w}_u) = \Psi_{\Delta t}^{\text{Rumoca}}(\hat{x}_k \boxplus \delta\mathbf{x}_k,\, u_k + \mathbf{w}_u) \boxminus \Psi_{\Delta t}^{\text{Rumoca}}(\hat{x}_k, u_k)$$
  $$\Phi_{15} = \left.\frac{\partial \mathbf{e}}{\partial \delta\mathbf{x}_k}\right|_{(0,0)}, \qquad \Gamma_{15} = \left.\frac{\partial \mathbf{e}}{\partial \mathbf{w}_u}\right|_{(0,0)}$$
  This automatically captures exact $-\hat{\boldsymbol{\omega}}\times\delta\boldsymbol{\theta}$ transport, $-\hat{C}_{ib}[\hat{\mathbf{f}}]_\times\delta\boldsymbol{\theta}$ attitude-velocity coupling, the WGS-84 J2 gravity gradient $\partial\mathbf{g}_{\text{J2}}/\partial\mathbf{r}$, and RK2/RK4 discretization terms without writing a single line of analytical Jacobian math.
  - Optionally exported once with `ca.Function.generate` and compiled to `build/libins_mekf_jac.so` for `~2 µs`/call runtime (keeping `200 Hz` ascent under `~1 s`).
- **Covariance propagation (`200 Hz`):** $P_{k+1|k} = \Phi_{15} P_{k|k} \Phi_{15}^T + \Gamma_{15} Q_u \Gamma_{15}^T + Q_b \Delta t$, where $Q_u$ and $Q_b$ come directly from `LN200S` ARW/VRW and Gauss-Markov bias parameters.
- **GPS measurement update (`5 Hz`):**
  - Predicted fix $\hat{\mathbf{z}} = [\hat{\mathbf{r}}_{\text{gps}},\, \hat{\mathbf{v}}_{\text{gps}}]^T$ from Rumoca's `StrapdownINS` `refresh_algebraics`.
  - Observation Jacobian $H_{6\times 15} = \left.\frac{\partial h_{\text{gps}}^{\text{Rumoca}}(\hat{x}\boxplus\delta\mathbf{x}, u)}{\partial \delta\mathbf{x}}\right|_{\delta\mathbf{x}=0}$ via CasADi AD on `StrapdownINS_casadi.py` (automatically matching exact lever-arm coupling $-\hat{C}_{ib}[\Delta\mathbf{r}_{\text{gps/imu}}^b]_\times$ and $-\hat{C}_{ib}[\hat{\boldsymbol{\omega}}^b \times \Delta\mathbf{r}_{\text{gps/imu}}^b]_\times$).
  - **Joseph-form covariance update** for positive-definiteness, followed by $\hat{x}^+ = \hat{x}^- \boxplus K(\mathbf{z} - \hat{\mathbf{z}})$ and error-state reset.

### 5.4 `nav_filter = "ukf"` (`ManifoldUKF` / USQUE)

- **Sigma-point generation (`2n + 1 = 31` points, `n = 15`):** Merwe scaled unscented transform ($\alpha, \beta = 2, \kappa = 0$) with $S = \text{chol}((n + \lambda)P_{15})$ and $\mathcal{X}_i = \hat{x}_k \boxplus (\pm S_{:,i})$ (with jitter fallback if needed to guarantee PSD Cholesky).
- **Nonlinear propagation (`200 Hz`):** Propagates all `31` sigma points **directly through Rumoca's compiled `StrapdownINS` ODE** via `libins_plant.so` C99 RK2/RK4 batch calls (with an optional `jax.vmap` backend on `build/jax/StrapdownINS_jax.py` for vectorized / GPU experimentation).
- **Intrinsic manifold recombination:**
  - Computes weighted quaternion mean on $SO(3)$ via Markley's eigendecomposition (or iterative tangent-space averaging), and weighted Euclidean means for $\mathbf{r}, \mathbf{v}, \mathbf{b}_g, \mathbf{b}_a$.
  - Forms tangent-space residuals $\delta\mathcal{X}_i^- = \mathcal{X}_i^- \boxminus \hat{x}^-$ and predicted covariance $P^- = \sum W_i^{(c)} \delta\mathcal{X}_i^- (\delta\mathcal{X}_i^-)^T + Q_d$ (using Rumoca AD noise mapping $Q_d = \Gamma_{15} Q_u \Gamma_{15}^T + Q_b \Delta t$, or optional augmented noise sigma points).
- **GPS measurement update (`5 Hz`):**
  - Evaluates all `31` sigma points directly through Rumoca's `StrapdownINS` `refresh_algebraics` to obtain predicted GPS fixes $\mathcal{Z}_i = h_{\text{gps}}^{\text{Rumoca}}(\mathcal{X}_i^-, u_k)$.
  - Forms $\hat{\mathbf{z}}$, innovation covariance $P_{zz} = \sum W_i^{(c)}(\mathcal{Z}_i - \hat{\mathbf{z}})(\mathcal{Z}_i - \hat{\mathbf{z}})^T + R_{\text{gps}}$, cross-covariance $P_{xz} = \sum W_i^{(c)}\delta\mathcal{X}_i^-(\mathcal{Z}_i - \hat{\mathbf{z}})^T$, gain $K = P_{xz} P_{zz}^{-1}$, state update $\hat{x}^+ = \hat{x}^- \boxplus K(\mathbf{z} - \hat{\mathbf{z}})$, and symmetrized/PSD-guarded covariance update $P^+ = P^- - K P_{zz} K^T$.

### 5.5 Onboard Mass, Stage & Burnout Estimation

- Tracks estimated active mass $\hat{m}(t)$ by open-loop integration from detected ignition (`m_0 - mdot * t_burn`).
- Detects S1 and S2 burnout solely from filtered IMU axial specific force ($\hat{f}_x < 1.0\,g$ held for `0.05 s`), never reading truth mass or truth burnout flags.
- Publishes estimated CM state $(\hat{\mathbf{r}}_{\text{cm}}, \hat{\mathbf{v}}_{\text{cm}}, \hat{q}_{ib}, \hat{\boldsymbol{\omega}}_b, \hat{m})$ to Guidance and Control.

---

## 6. Guidance (G) & Attitude Control (C) (`python/gnc_controller.py`)

### 6.1 Guidance (`AscentGuidance`, `10 Hz`)

Targets a circular equatorial LEO (`h_target = 370 km`, `v_r = 0`, `v_θ = v_circ(r_target)`, `i = 0°`):

1. **`S1_BURN` (`0 → ~37.4 s`, vertical launch `90°`):**
   - `0–2.0 s`: Vertical tower clearance (`pitch = 90°`, `yaw = 90°` East).
   - `2.0–10.0 s`: Smooth pitchover kick from `90°` to `θ_kick` (`~77°–79°`) to initiate the energy-matched gravity turn.
   - `10.0–35.4 s`: Low-AoA gravity turn aligned with estimated Earth-relative velocity $\hat{\mathbf{v}}_{\text{rel}}$, plus a bounded pitch trim (`±3°`, attenuated through max-Q) driven by predicted ballistic coast apogee error $(h_{\text{apo,pred}} - h_{\text{target}})$.
   - `35.4–37.38 s`: Pre-burnout attitude hold and rate nulling ($\boldsymbol{\omega}_{\text{cmd}} \to 0$) to enter the unactuated coast cleanly without RCS.
2. **`COAST` (`~37.4 → ~277 s`, TVC = 0):**
   - Predicts time-to-apogee `t_to_apo` at `10 Hz` from EKF/UKF CM state $(\hat{\mathbf{r}}_{\text{cm}}, \hat{\mathbf{v}}_{\text{cm}})$.
   - Commands stage separation and S2 ignition when `t_to_apo <= Δt_pre` (computed dynamically from S2's PEG burn centroid `J / L ≈ 39.7 s`).
3. **`S2_BURN` (`61.19 s` fixed solid burn in vacuum):**
   - **Closed-loop Powered Explicit Guidance (PEG)** over remaining burn time $t_{\text{go}} = t_{b2} - (t - t_{\text{stage}})$: computes exact Tsiolkovsky thrust integrals (`b_0, b_1, c_0, c_1`) and solves the `2×2` linear system for linear-tangent pitch steering `(A, B)` driving $v_r(t_{\text{bo2}}) \to 0$ and $r(t_{\text{bo2}}) \to r_{\text{target}}$ (with terminal steering freeze for `t_go < 3.0 s` to prevent singular `1/t_go` spikes).
   - **GEMS excess-ΔV energy management:** compares remaining in-plane horizontal $\Delta V_{\text{rem}}$ against $\Delta V_{\text{req}} = v_{\text{circ}}(r_{\text{target}}) - \hat{v}_\theta + \Delta V_{\text{loss}}$; when $\Delta V_{\text{rem}} > \Delta V_{\text{req}}$, applies a symmetric out-of-plane yaw weave $\psi_{\text{gems}} = \arccos(\Delta V_{\text{req}}/\Delta V_{\text{rem}})$ (clamped `≤ 45°`), flipping sign at half-burn / via cross-track velocity feedback so net inclination change $\Delta i \to 0^\circ$.
4. **`ORBIT`:** Burnout confirmed via IMU; TVC commands zeroed (`δ_y_cmd = δ_z_cmd = 0`).

### 6.2 Control (`TVCAttitudeController`, `100 Hz`)

- Computes shortest-path 2-axis pointing error $(e_y, e_z)$ between estimated body nose axis $\hat{\mathbf{x}}_b = \hat{C}_{ib}[1, 0, 0]^T$ and guidance thrust unit vector $\hat{\mathbf{u}}_T$ (ignoring unactuated roll rotation around $\mathbf{x}_b$).
- **Outer angle loop with slew-rate limit:** $\omega_{y,\text{cmd}} = \text{sat}_{\omega_{\max}}(K_p e_y)$, $\omega_{z,\text{cmd}} = \text{sat}_{\omega_{\max}}(K_p e_z)$ with $\omega_{\max} \approx 50^\circ/\text{s}$, guaranteeing smooth, overshoot-free `< 2 s` reorientation at S2 ignition despite the `5 Hz` actuator lag.
- **Gain-scheduled / moment-normalized inner rate loop:**
  $$\tau_{y,\text{cmd}} = \hat{I}_{yy}(\hat{m})\,K_d(\omega_{y,\text{cmd}} - \hat{\omega}_y), \qquad \tau_{z,\text{cmd}} = \hat{I}_{zz}(\hat{m})\,K_d(\omega_{z,\text{cmd}} - \hat{\omega}_z)$$
  $$\delta_{y,\text{cmd}} = \text{sat}_{15^\circ}\!\left(\frac{\tau_{y,\text{cmd}}}{\hat{T}\,\hat{L}_{\text{tvc}}(\hat{m})}\right), \qquad \delta_{z,\text{cmd}} = \text{sat}_{15^\circ}\!\left(\frac{\tau_{z,\text{cmd}}}{\hat{T}\,\hat{L}_{\text{tvc}}(\hat{m})}\right)$$
- **Bandwidth & stability margin vs `5 Hz` (`31.4 rad/s`) TVC actuator:** With `K_d ≈ 5.0 rad/s` and `K_p ≈ 1.8 rad/s`, closed-loop attitude bandwidth sits at `~0.4–0.6 Hz` (`2.5–3.8 rad/s`, `ζ ≈ 0.85`), maintaining `> 8×` frequency separation below the `5 Hz` actuator pole (`> 60°` phase margin, `> 14 dB` gain margin) uniformly across the `15.6×` variation in `μ_δ`.

---

## 7. Simulation Harness, Plots & Implementation Steps

### 7.1 Coupled Simulation (`python/run_ascent_to_orbit.py`)

1. **Closed-loop ascent (`0 → t_bo2`, `~340 s`):** Fixed `200 Hz` (`Δt = 0.005 s`) RK4 loop integrating the 14-state C99 plant (`build/librocket_plant.so`) + 2-state `5 Hz` TVC actuator, sampling `LN200S` IMU at `200 Hz` and `TR2S_LEO_LV` GPS at `5 Hz`, running `MEKF` or `UKF` predict at `200 Hz` / update at `5 Hz`, attitude control at `100 Hz`, and guidance at `10 Hz`. Exact sub-step event handling at S1 burnout, GNC-commanded staging (`4.623662 m` CM handoff), and S2 burnout.
2. **8-hour orbital verification (`t_bo2 → 28,800 s`):** Hands burnout state into `solve_ivp(..., method="DOP853", rtol=1e-12, atol=1e-12)` so long-horizon J2 energy, `|h|`, and quaternion-norm conservation checks remain unchanged.
3. **CLI & outputs:**
   - Add `--nav-filter {mekf,ukf,both}` (default `mekf`).
   - Emit JSON metrics (`results/ascent_to_orbit_metrics.json`), trajectory CSV, and diagnostic plots:
     - `results/plots/ascent_to_orbit.png`: Equatorial ECI orbit comparison (Nominal Case 17 re-entry vs open-loop `149 × 6,042 km` vs closed-loop GNC circular `~370 km`), 8-hour altitude, ascent speed/FPA, and conservation diagnostics.
     - `results/plots/ascent_to_orbit_gnc.png`: TVC commanded vs achieved `(δ_y, δ_z)` showing `5 Hz` lag & `±15°` limits, AoA / max-Q profile, and MEKF/UKF position `[m]`, velocity `[m/s]`, attitude `[deg]`, and gyro/accel bias errors with `±3σ` covariance bounds across max-Q and staging.

### 7.2 Ordered Implementation Steps

1. Create `modelica/RocketSim/Navigation/{package.mo,StrapdownINS.mo}`; register `"ins"` in `python/build_plants.py` and `python/c_plant_wrapper.py`; run `make plants` and add `StrapdownINS` codegen/AD checks to `tests/test_codegen_and_ad.py`.
2. Create `python/gnc_hardware.py` (`TVCActuator`, `LN200S` `IMUModel`, `TR2S_LEO_LV` `GPSModel`) with lever-arm kinematics and exact staging continuity.
3. Create `python/gnc_controller.py` (`ErrorStateMEKF`, `ManifoldUKF`, `AscentGuidance`, `TVCAttitudeController`, `AscentGNCController(nav_filter=...)`) consuming Rumoca `libins_plant.so`, `StrapdownINS_casadi.py` (optional C-compiled `build/libins_mekf_jac.so`), and optional `StrapdownINS_jax.py` `vmap` backend.
4. Update `python/run_ascent_to_orbit.py` and `python/build_pages.py` to run closed-loop ascent-to-circular-orbit (`--nav-filter {mekf,ukf,both}`), generate plots/metrics, and keep nominal Case 17 and open-loop baseline runs side-by-side.
5. Add tests in `tests/test_ascent_to_orbit.py`, run `pytest`, `ruff check`, and `make secret-check`, and update `plan.md` completed milestones.

---

## 8. Verification & Acceptance Criteria (`pytest`)

- **Rumoca `StrapdownINS` codegen & AD:** Balanced, matched, `0` algebraic loops across `c-ode`, `casadi-ode`, `jax-ode`, `rust-fixed-ode`; `16` states, `6` inputs; CasADi AD `Φ_15`, `Γ_15`, and `H_6x15` match central finite differences to `< 1e-7`.
- **TVC actuator unit tests:** `5 Hz` step response matches $1 - e^{-2\pi(5)t}$ within `1e-3`; circular cone clamps at `15.0°`; zero roll torque (`M_ctrl_bx == 0`); exact axial cosine thrust loss.
- **IMU/GPS sensor & lever-arm tests:** Nonzero `ω_b` and `ω_dot_b` produce exact $\dot{\boldsymbol{\omega}}_b \times \mathbf{r}_{\text{imu/cm}}^b + \boldsymbol{\omega}_b \times (\boldsymbol{\omega}_b \times \mathbf{r}_{\text{imu/cm}}^b)$; `LN200S` does not saturate at `26.83 g`; GPS and IMU physical ECI positions/velocities are continuous to `< 1e-12 m` across the `4.623662 m` staging shift.
- **Navigation filter consistency (`mekf` and `ukf`):** Under `LN200S` + `TR2S_LEO_LV` noise, both filters stay within `3σ` bounds (`< 5 m` position, `< 0.15 m/s` velocity, `< 0.2°` attitude post-convergence) with zero transient spike across staging; `MEKF` and `UKF` agree closely on the nominal flight.
- **Closed-loop circular orbit insertion (vertical `90°` launch, both filters):**
  - Sustained near-circular LEO: `e < 0.01`, `min_orb_alt_km > 330 km`, `|ha - hp| < 120 km`, `n_orbits >= 4.5` in 8 h.
  - Long-horizon conservation: `rel_e_j2_drift < 1e-10`, `rel_h_drift < 1e-10`, `max_q_err_orb < 1e-9`.
- **Dispersion check:** Circular orbit insertion succeeds under a `15 m/s` crosswind disturbance and `±2°` initial pad-tilt perturbation.
- **Regression:** All 37 NASA NESC check-cases and RocketPy bridge tests remain untouched and green.
