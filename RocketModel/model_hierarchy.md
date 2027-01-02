# Modelica Model Hierarchy & Call Graph

Complete inheritance (`extends`), conditional composition, and package-call (`import`) relationships across all `.mo` modules under [`RocketModel/`](./).

- **Solid arrow (`──►`)**: `extends` inheritance
- **Dashed arrow (`- -►`)**: conditional submodel composition (`if enable_*`) or build-time specialization
- **Dotted arrow (`· ·►`)**: package `import` / function call
- `Constants.mo` is imported by almost every model/package; it is omitted from the graph edges for readability and listed in the summary table below.

```mermaid
flowchart TB
    subgraph BuildSpec["Build-Time Specialization (sim/py/build_plants.py)"]
        UNI_A["RigidBody6DOF_Atmos<br/>(13 states, inline)"]
        UNI_R["RigidBody6DOF_Rocket<br/>(14 states, inline)"]
        UNI_O["RigidBody6DOF_Orbital<br/>(13 states, inline)"]
        UNI_H["RigidBody6DOF_HL20<br/>(13 states, inline)"]
        UNI_L["RigidBody6DOF_Lunar<br/>(13 states, inline)"]
        AUTO["RocketPlant6DOF_Autonomous<br/>(25 states, inline)"]
        ELEC["RocketPlant6DOF_TwoStageLV<br/>(42 states, inline)"]
    end

    subgraph Gen["RocketModel.Generated (from params/*.toml)"]
        VB["VehicleBase (partial package)"]
        VNESC["VehicleNESC"]
        VELEC["VehicleTwoStageLV"]
    end

    subgraph Plant["RocketModel.Plant"]
        CORE["CoreRigidBody6DOF (partial)<br/>13 states, full 3×3 I_mat"]
        UNIFIED["RigidBody6DOF<br/>14 states default (hybrid)"]
        EA["EarthAtmosphereBase6DOF (partial)<br/>geodesy, J2, NED/Euler, tas, qbar"]
        RB["RigidBodyBase6DOF (partial)<br/>US76, wind shear, diag J_body"]
        ROCKET["RocketPlant6DOF<br/>14 states default"]
        RP["RocketPyPlant6DOF<br/>13 states"]
    end

    subgraph Nav["RocketModel.Navigation"]
        INS["StrapdownINS<br/>16 states, 6 IMU inputs"]
    end

    subgraph HW["RocketModel.Hardware"]
        TVC["TVCActuator<br/>+2 states"]
        THR["ThrottleActuator<br/>+1 state"]
        IMU["IMUSensor<br/>+6 states"]
        GPS["GPSSensor<br/>+3 states"]
    end

    subgraph Dyn["RocketModel.Dynamics"]
        SLOSH["PropellantSlosh<br/>+8 states"]
        FLEX["FlexBody<br/>+8 states"]
    end

    subgraph Veh["RocketModel.Vehicle"]
        PROP["Propulsion"]
        MASS["MassProperties"]
        AERO["Aero"]
        BAERO["BarrowmanAero"]
        TBL["Table1D"]
    end

    subgraph Env["RocketModel.Environment"]
        GEO["Geodesy"]
        GJ2["GravityJ2"]
        US76["USStandardAtmosphere1976"]
        EO["EarthOrientation"]
        GH["GravityHarmonics"]
        LG["LunarGravity8x8"]
        TB["ThirdBodyEphemeris"]
        MET["ThermosphereMET"]
    end

    subgraph MathPkg["RocketModel.Math"]
        QUAT["Quat"]
    end

    %% Build-time specialization
    UNI_A -.->|"enable_earth_atmos"| UNIFIED
    UNI_R -.->|"enable_earth_atmos, enable_propulsion"| UNIFIED
    UNI_O -.->|"enable_earth_orbital"| UNIFIED
    UNI_H -.->|"enable_earth_atmos, enable_hl20_aero"| UNIFIED
    UNI_L -.->|"enable_lunar_env"| UNIFIED
    AUTO -.->|"enable_tvc/imu/gps = true"| ROCKET
    ELEC -.->|"Vehicle=VehicleTwoStageLV,<br/>all 6 enable_* = true"| ROCKET
    VNESC --> VB
    VELEC --> VB
    ROCKET -.->|"replaceable Vehicle"| VB

    %% Inheritance (extends)
    UNIFIED --> CORE
    EA --> CORE
    RB --> EA
    RP --> EA
    ROCKET --> RB

    %% Conditional hardware & dynamics composition
    ROCKET -.->|"if enable_tvc"| TVC
    ROCKET -.->|"if enable_throttle"| THR
    ROCKET -.->|"if enable_imu"| IMU
    ROCKET -.->|"if enable_gps"| GPS
    ROCKET -.->|"if enable_slosh"| SLOSH
    ROCKET -.->|"if enable_flex"| FLEX

    %% Plant -> Vehicle / Environment / Math calls
    CORE -.-> QUAT
    EA -.-> QUAT
    EA -.-> GEO
    EA -.-> GJ2
    RB -.-> US76
    ROCKET -.-> PROP
    ROCKET -.-> MASS
    ROCKET -.-> AERO
    RP -.-> US76
    RP -.-> TBL
    RP -.-> BAERO
    UNIFIED -.-> QUAT
    UNIFIED -.-> GEO
    UNIFIED -.-> GJ2
    UNIFIED -.-> US76
    UNIFIED -.-> EO
    UNIFIED -.-> GH
    UNIFIED -.-> LG
    UNIFIED -.-> TB
    UNIFIED -.-> MET
    UNIFIED -.-> PROP
    UNIFIED -.-> MASS
    UNIFIED -.-> AERO

    %% Navigation -> Environment / Math calls
    INS -.-> QUAT
    INS -.-> GJ2

    %% Inter-package calls
    BAERO -.-> TBL
    LG -.-> GH
    TB -.-> EO
```

> **Tip:** In GitHub / VS Code Markdown preview, the Mermaid diagram renders interactively. The `──►` solid arrows trace the vertical inheritance chain, while `- -►` arrows show runtime/compile-time dependencies (`TVCActuator`, `ThrottleActuator`, `IMUSensor`, `GPSSensor`, `PropellantSlosh`, `FlexBody`, `Vehicle`, `Environment`, `Math`).

## Compiled Targets (`sim/py/build_plants.py`)

| Build Target (`short`) | Source Model | States | Purpose |
|---|---|---:|---|
| `unified` | `RocketModel.Plant.RigidBody6DOF` | 14 | All-in-one hybrid 6-DoF model (all modes enabled) |
| `unified_atmos` | `RigidBody6DOF_Atmos` *(inline)* | 13 | Lean NESC Atmos 01–10 passive cases |
| `unified_rocket` | `RigidBody6DOF_Rocket` *(inline)* | 14 | Lean NESC Atmos 17 staged rocket |
| `unified_orbital` | `RigidBody6DOF_Orbital` *(inline)* | 13 | Lean NESC Orbit 02–11 scenarios (26 cases) |
| `unified_hl20` | `RigidBody6DOF_HL20` *(inline)* | 13 | Lean NASA HL-20 reentry check-cases |
| `unified_lunar` | `RigidBody6DOF_Lunar` *(inline)* | 13 | Lean NASA NESC 2023 Lunar check-cases (17 cases) |
| `rocket` | `RocketModel.Plant.RocketPlant6DOF` | 14 | C99 HIL, open-loop ascent, JAX RL |
| `rocketpy` | `RocketModel.Plant.RocketPyPlant6DOF` | 13 | RocketPy real-flight validation & OpenMP Monte Carlo |
| `autonomous_rocket` | `RocketPlant6DOF(enable_tvc/imu/gps=true)` *(inline)* | 25 | Closed-loop GNC ascent (TVC + LN-200S IMU + TR-2S GPS) |
| `two_stage_lv_rocket` | `RocketPlant6DOF(Vehicle=VehicleTwoStageLV, all enable_*=true)` *(inline)* | 42 | Two-stage LOX/RP-1 TwoStageLV-class rocket with throttle, slosh, and flex |
| `ins` | `RocketModel.Navigation.StrapdownINS` | 16 | Strapdown INS ODE & CasADi AD Jacobians for `controller/gnc_c/` |

## `RocketModel.Constants` Consumers

Imported directly by: `Math.Quat`, `Environment.{EarthOrientation, Geodesy, GravityHarmonics, GravityJ2, ThermosphereMET, ThirdBodyEphemeris, USStandardAtmosphere1976}`, `Vehicle.{Aero, Propulsion}`, `Hardware.{IMUSensor, TVCActuator}`, `Dynamics.{PropellantSlosh, FlexBody}`, `Navigation.StrapdownINS`, and `Plant.{CoreRigidBody6DOF, EarthAtmosphereBase6DOF, RigidBody6DOF}`.

*(Not importing `Constants`: `Vehicle.{MassProperties, Table1D, BarrowmanAero}`, `Hardware.{GPSSensor, ThrottleActuator}`, and plant subclasses that inherit `Constants` transitively.)*

> **TwoStageLV tuning note:** `VehicleTwoStageLV` S1 vacuum thrust is 248 kN (raised from 224 kN); see `docs/flex_slosh_plan.md` §4 for measured ascent results. Slosh/flex/throttle are off in the NESC builds (14/25 states).
