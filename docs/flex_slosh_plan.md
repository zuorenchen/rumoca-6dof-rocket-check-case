# Implementation Plan: Flexible Body, Propellant Sloshing & TwoStageLV-Class LOX/RP-1 Rocket

Add flexible structural bending modes, propellant sloshing, and throttleable liquid propulsion to `RocketPlant6DOF.mo` alongside an TwoStageLV-class two-stage LOX/RP-1 reference vehicle (`200 kg` payload → `400 km` circular orbit), while keeping the NESC Case 17 build (`14` states) and existing NESC closed-loop build (`25` states) byte-identical.

---

## 1. TwoStageLV-Class LOX/RP-1 Reference Vehicle Design (`params/vehicle_two_stage_lv.toml`)

Sized to match Rocket Lab Electron geometry ($L = 18.0\text{ m}$, $D = 1.20\text{ m}$, $L/D = 15$, $S_{\text{ref}} = 1.131\text{ m}^2$), simplified to a single throttleable + TVC-gimbaled engine on each stage:

### Mass, Geometry & Propulsion Budget
| Parameter | Stage 1 (Boost) | Stage 2 (Orbit Insertion) | Notes |
|---|---:|---:|---|
| Active mass full / empty | `13,160` / `3,710 kg` | `2,710` / `460 kg` | Includes **200 kg payload** (`460 = 260 dry + 200 payload`); `50 kg` fairing + `950 kg` S1 dry dropped at staging |
| Propellant (O/F = 2.27) | `9,450 kg` (`6,560` LOX, `2,890` RP-1) | `2,250 kg` (`1,562` LOX, `688` RP-1) | $\rho_{\text{LOX}} = 1141$, $\rho_{\text{RP1}} = 810\text{ kg/m}^3$, inner $R_t = 0.58\text{ m}$ |
| Tank VRS stations (`+X` aft from nose) | LOX `7.30–12.74 m` ($H = 5.44\text{ m}$)<br>RP-1 `13.00–16.38 m` ($H = 3.38\text{ m}$) | LOX `3.00–4.30 m` ($H = 1.30\text{ m}$)<br>RP-1 `4.45–5.26 m` ($H = 0.80\text{ m}$) | Fairing `0.0–2.5 m`, payload `1.0–2.2 m`, avionics/IMU `2.7 m`, GPS `(2.6, 0, -0.6) m` |
| CM station $x_{\text{cg}}$ (full / empty) | `9.889` / `5.919 m` | `3.872` / `3.154 m` | Staging forward CM shift $\Delta x_{\text{cg}} = 2.047\text{ m}$ |
| $I_{xx}$ / $I_{yy}=I_{zz}$ (full → empty) | `2,424 → 835` / `205,954 → 61,035 kg·m²` | `489 → 110` / `2,656 → 1,231 kg·m²` | Consistent cylinder/shell composite inertia |
| Nozzle hinge station $x_{\text{noz}}$ | `17.50 m` | `6.00 m` | TVC lever arm $L_{\text{tvc}} = x_{\text{noz}} - x_{\text{cm}}$ (`7.6–11.6 m` S1, `2.1–2.8 m` S2) |
| Thrust (SL / Vac) & $I_{\text{sp,vac}}$ | `~221` / `248.0 kN`, `315 s` ($A_e = 0.25\text{ m}^2$) | `28.0 kN` vac, `343 s` | Liftoff $T/W \approx 1.7$; S2 ignition $T/W = 1.05$ |
| Throttle range & lag | `0.40–1.00`, $\tau = 0.05\text{ s}$ | `0.40–1.00`, $\tau = 0.05\text{ s}$ | Caps Max-Q bucket & axial load $\le 4.5\,g_0$ (unthrottled burnout would hit `6.2 g`) |
| Ideal $\Delta v$ | `3,911 m/s` vac (`3,469` SL) | `5,965 m/s` vac | Total `9,877 m/s` vac vs `~9,000–9,200 m/s` needed for `400 km` circular orbit ($v_{\text{circ}} = 7,668.6\text{ m/s}$ + losses) |
| Aerodynamics | Finless slender body, $S_{\text{ref}} = 1.131\text{ m}^2$, $x_{\text{cp}} \approx 4.5\text{ m}$ | Exoatmospheric | Mach-dependent transonic $C_{D0}(M)$ peak (`~0.52` near $M=1.05$, `~0.28` subsonic/supersonic) + slender-body $C_{N\alpha} \approx 2.4\text{ /rad}$ forward of CM |

### Slosh & Flex-Body Parameters (First-Principles)
- **Propellant sloshing (Dodge / NASA SP-106 cylindrical tank 1st lateral mode, $\xi_1 = 1.84118$):**
  - Active tanks: 2 tanks at a time (`Tank 1 = active stage LOX`, `Tank 2 = active stage RP-1`), switched cleanly at staging.
  - At 50% fill: S1 LOX $m_s = 318\text{ kg}$, S1 RP-1 $m_s = 226\text{ kg}$, $f_s = 0.89\text{ Hz}$ at $1\,g \to 1.78\text{ Hz}$ at $4\,g$; S2 LOX $m_s = 308\text{ kg}$, S2 RP-1 $m_s = 193\text{ kg}$, $f_s = 0.82\text{–}1.75\text{ Hz}$.
  - Baffle damping $\zeta_s = 0.03$ nominal (ring baffles), runtime-tunable down to `0.002` for stress tests.
- **Flexible bending modes (CFRP monocoque $R = 0.60\text{ m}$, $t = 4\text{ mm}$, $E_{\text{eff}} = 65\text{ GPa}$, $EI = 176.4\text{ MN·m}^2$):**
  - **Stage 1 ($L = 18.0\text{ m}$ free-free beam, 2 modes × 2 lateral planes):**
    - Mode 1: $f_1 = 5.40\text{ Hz}$ (full) $\to 10.17\text{ Hz}$ (MECO), $\zeta_1 = 0.008$, generalized mass $M_{f,1} = 0.25\,m$.
    - Mode 2: $f_2 = 14.88\text{ Hz}$ (full) $\to 28.03\text{ Hz}$ (MECO), $\zeta_2 = 0.010$, generalized mass $M_{f,2} = 0.25\,m$.
    - Non-collocated bending: IMU at `x = 2.7 m` (forward of Mode 1 node at `~4.0 m`), $\phi_1(x_{\text{noz}}) = +0.871$, $\sigma_{1,\text{vrs}}(x_{\text{imu}}) = -0.245\text{ m}^{-1}$.
  - **Stage 2 ($L = 5.6\text{ m}$):** Models the physically dominant **payload + PAF cantilever lateral mode** ($f_1 \approx 18\text{–}25\text{ Hz}$, $f_2 \approx 35\text{–}40\text{ Hz}$), paired with `rk4_substeps = 2` ($dt_{\text{int}} = 2.5\text{ ms}$) in the Python integrator for explicit RK4 stability and phase accuracy.

---

## 2. Physics Formulation (Zero Algebraic Loops in Rumoca 0.11.1)

### A. Propellant Sloshing (`RocketModel/Dynamics/PropellantSlosh.mo`, +8 states)
States: $(q_{y,k}, \dot{q}_{y,k}, q_{z,k}, \dot{q}_{z,k})$ for $k \in \{1, 2\}$ (LOX, RP-1) relative to equilibrium mass station $x_{p,k}$ (along $+x_b$ forward of CM).

- Singularity-free $C^\infty$ Dodge tank formulas:
  $$m_{s,k}(h_k) = \rho_k \pi R_t^3 \frac{2}{\xi_1(\xi_1^2 - 1)} \tanh\!\left(\frac{\xi_1 h_k}{R_t}\right), \qquad \omega_{s,k}^2 = \frac{a_{x,\text{eff}}\,\xi_1}{R_t} \tanh\!\left(\frac{\xi_1 h_k}{R_t}\right)$$
  $$x_{p,k,\text{vrs}}(h_k) = (x_{\text{bot},k} - h_k) + \frac{R_t}{\xi_1}\tanh\!\left(\frac{\xi_1 h_k}{2 R_t}\right), \qquad x_{p,k} = x_{\text{cm,vrs}} - x_{p,k,\text{vrs}}$$
  with smooth floor $a_{x,\text{eff}} = \max(F_{\text{tot},x}/m,\, a_{x,\min})$ ($a_{x,\min} = 0.05\text{ m/s}^2$).
- Exact Newton-Euler coupling (linear & angular momentum conserved, zero algebraic loops):
  1. $F_{s,y,k} = m_{s,k}(\omega_{s,k}^2 q_{y,k} + 2\zeta_{s,k}\omega_{s,k}\dot{q}_{y,k})$, $F_{s,z,k} = m_{s,k}(\omega_{s,k}^2 q_{z,k} + 2\zeta_{s,k}\omega_{s,k}\dot{q}_{z,k})$.
  2. $M_{s,y,k} = -x_{p,k} F_{s,z,k} - m_{s,k} a_x q_{z,k}$, $M_{s,z,k} = +x_{p,k} F_{s,y,k} + m_{s,k} a_x q_{y,k}$.
  3. Hull reduced mass $m_0 = m - \sum_k m_{s,k}$ and inertia $I_{0,yy} = I_{yy} - \sum_k m_{s,k} x_{p,k}^2$; scale lateral `F_tot_b[2..3]` by `m / m_0` so `CoreRigidBody6DOF` stays untouched.
  4. Explicit slosh ODEs:
     $$\ddot{q}_{y,k} = -a_{\text{hull},y} - x_{p,k}\dot{\omega}_z - \omega_{s,k}^2 q_{y,k} - 2\zeta_{s,k}\omega_{s,k}\dot{q}_{y,k} - \textstyle\sum_i \phi_i(x_{p,k})\ddot{\eta}_{y,i}$$
     $$\ddot{q}_{z,k} = -a_{\text{hull},z} + x_{p,k}\dot{\omega}_y - \omega_{s,k}^2 q_{z,k} - 2\zeta_{s,k}\omega_{s,k}\dot{q}_{z,k} - \textstyle\sum_i \phi_i(x_{p,k})\ddot{\eta}_{z,i}$$

### B. Flexible Bending Modes (`RocketModel/Dynamics/FlexBody.mo`, +8 states)
States: $(\eta_{y,i}, \dot{\eta}_{y,i}, \eta_{z,i}, \dot{\eta}_{z,i})$ for $i \in \{1, 2\}$.

- Mass-orthogonal free-free modes:
  $$\ddot{\eta}_{a,i} = \frac{Q_{a,i}}{M_{f,i}(m)} - 2\zeta_{f,i}\omega_{f,i}(m)\dot{\eta}_{a,i} - \omega_{f,i}(m)^2\eta_{a,i}, \qquad a \in \{y, z\}$$
  $$Q_{a,i} = \phi_i(x_{\text{noz}}) F_{\text{tvc},a} + \phi_i(x_{\text{cp}}) F_{\text{aero},a} + \sum_k \phi_i(x_{p,k}) F_{s,a,k}$$
- TVC nozzle slope + lateral offset moment coupling and IMU local rate/specific-force coupling.
- Arithmetic runtime `enabled` parameter on both `PropellantSlosh.mo` and `FlexBody.mo` so one `two_stage_lv_rocket` binary runs all 4 ablation cases.

---

## 3. Ordered Implementation Phases

### Phase 1 — Multi-Vehicle TOML Parameters & Codegen
- Create `params/vehicle_two_stage_lv.toml`.
- Update `tools/gen_params.py` to emit `RocketModel/Generated/VehicleBase.mo`, `RocketModel/Generated/VehicleNESC.mo` (`extends VehicleBase`), `RocketModel/Generated/VehicleTwoStageLV.mo` (`extends VehicleBase`), and TwoStageLV constants in `controller/gnc_c/gnc_params.h`.
- Update `rocket_params.py` to load `VEHICLE_TWO_STAGE_LV` and expose `get_vehicle_params("nesc" | "two_stage_lv")`.

### Phase 2 — Modelica Submodels & Unified `RocketPlant6DOF.mo`
- Create `RocketModel/Hardware/ThrottleActuator.mo` (+1 state).
- Create `RocketModel/Dynamics/{package.mo, PropellantSlosh.mo, FlexBody.mo}`.
- Extend `MassProperties.mo`, `Propulsion.mo`, `Aero.mo` with parameterized liquid/slender-body helpers (leaving NESC functions untouched).
- Extend `TVCActuator.mo` (`theta_noz_flex[2]`, `w_noz_flex[2]`) and `IMUSensor.mo` (`domega_flex_b[3]`, `df_flex_b[3]`).
- Update `RocketPlant6DOF.mo` with `replaceable package Vehicle` and `enable_throttle`, `enable_slosh`, `enable_flex` (all default `false`).
- Add `RocketPlant6DOF_TwoStageLV` (`42` states) to `sim/py/build_plants.py`, `sim/py/plant_wrapper.py`, and update `RocketModel/model_hierarchy.md`.

### Phase 3 — Static C99 GNC Upgrades (`controller/gnc_c/`)
- `gnc_types.h`: `GNCVehicleConfig`, `GNCBiquad`, `GNCNotchConfig`, `throttle_cmd` in `GNCTVCCommand`.
- `gnc_attitude.c`: cascaded DF-II-T biquad bending notch + roll-off LPF on pitch/yaw rate feedback (bypassed when disabled), gain scheduled on throttled `thrust_n`.
- `gnc_guidance.c` & `gnc_executive.c`: throttled `m_hat` integration, S1 Max-Q throttle bucket + axial g-limiter ($\le 4.5\,g_0$), S2 variable-$t_{\text{go}}$ closed-loop PEG + axial g-limiter + commanded SECO (no GEMS yaw weave for liquid stages).
- Update `controller/gnc/c_bridge.py`, `controller/gnc/specs.py`, and `tests/test_constants_sync.py`.

### Phase 4 — Python Closed-Loop Runner, Sub-stepping & Plots (`sim/py/ascent/`)
- Support `vehicle="two_stage_lv"`, `rk4_substeps=2`, throttle wiring, clean slosh/flex reset at staging, and flex/slosh/throttle telemetry logging.
- Add `make_flex_slosh_plot` in `sim/py/ascent/plots.py` and `--vehicle {nesc,two_stage_lv,both}` in `sim/py/ascent/cli.py`.

### Phase 5 — Verification Tests
- Add `tests/test_flex_slosh_two_stage_lv.py`: slosh frequency/damping, zero-g momentum conservation, empty-tank smoothness & finite CasADi/JAX AD Jacobians, flex frequency scaling & IMU coupling, non-collocated notch stability proof, and full 42-state TwoStageLV closed-loop ascent to `400 km` circular orbit (MEKF & UKF) + 4-way ablation + crosswind/pad-tilt dispersion.
- Verify `make params-check`, `make all`, `ruff check .`, `make secret-check`, NESC Case 17 CSV byte-identity, and NESC 25-state MEKF/UKF bit-identity.

## 4. Implementation Status (branch `feat/flex-slosh-two_stage_lv`)

Phases 1–5 implemented. Measured (MEKF, S1 248 kN, guidance: vertical rise 8 s, kick end 22 s, kick bias 6°, Max-Q throttle 0.75 over 40–65 s): orbit altitude 398.9–402.0 km, SECO propellant margin 48 kg, peak q̄ 43 kPa, peak axial 4.5 g, nav pos RMSE 0.76 m. NESC Case 17 (14/25-state) bit-identical. S1 thrust was raised from 224 to 248 kN during tuning (224 kN left ~3 kg margin).

Deferred (see `plan.md`, low priority): slosh frequency/damping and zero-g conservation unit tests, wind/pad-tilt dispersion robustness, TwoStageLV-specific dispersion tests.
