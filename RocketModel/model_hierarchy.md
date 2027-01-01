# Modelica Model Hierarchy & Call Graph

Complete inheritance (`extends`), conditional composition, and package-call (`import`) relationships across all `.mo` modules under [`RocketModel/`](./).

- **Solid arrow (`──►`)**: `extends` inheritance
- **Dashed arrow (`- -►`)**: conditional submodel composition (`if enable_*`) or build-time specialization
- **Dotted arrow (`· ·►`)**: package `import` / function call
- `Constants.mo` is imported by almost every model/package; it is omitted from the graph edges for readability and listed in the summary table below.

```mermaid
flowchart TB
    subgraph BuildSpec["Build-Time Specialization (sim/py/build_plants.py)"]
        AUTO["RocketPlant6DOF_Autonomous<br/>(25 states, inline sess.loads)"]
        ELEC["RocketPlant6DOF_TwoStageLV<br/>(42 states, inline sess.loads)"]
    end

    subgraph Gen["RocketModel.Generated (from params/*.toml)"]
        VB["VehicleBase (partial package)"]
        VNESC["VehicleNESC"]
        VELEC["VehicleTwoStageLV"]
    end

    subgraph Plant["RocketModel.Plant"]
        CORE["CoreRigidBody6DOF (partial)<br/>13 states, full 3×3 I_mat"]
        EA["EarthAtmosphereBase6DOF (partial)<br/>geodesy, J2, NED/Euler, tas, qbar"]
        RB["RigidBodyBase6DOF (partial)<br/>US76, wind shear, diag J_body"]
        PB["PassiveBodyBase6DOF (partial)<br/>constant mass, isotropic drag"]
        ROCKET["RocketPlant6DOF<br/>14 states default"]
        SPHERE["PassiveSphere6DOF<br/>13 states"]
        BRICK["PassiveBrick6DOF<br/>13 states"]
        ORB["OrbitalSpacecraft6DOF<br/>13 states"]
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
        TB["ThirdBodyEphemeris"]
        MET["ThermosphereMET"]
    end

    subgraph MathPkg["RocketModel.Math"]
        QUAT["Quat"]
    end

    %% Build-time specialization
    AUTO -.->|"enable_tvc/imu/gps = true"| ROCKET
    ELEC -.->|"Vehicle=VehicleTwoStageLV,<br/>all 6 enable_* = true"| ROCKET
    VNESC --> VB
    VELEC --> VB
    ROCKET -.->|"replaceable Vehicle"| VB

    %% Inheritance (extends)
    EA --> CORE
    ORB --> CORE
    RB --> EA
    RP --> EA
    PB --> RB
    ROCKET --> RB
    SPHERE --> PB
    BRICK --> PB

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
    ORB -.-> QUAT
    ORB -.-> GEO
    ORB -.-> EO
    ORB -.-> GH
    ORB -.-> TB
    ORB -.-> MET

    %% Navigation -> Environment / Math calls
    INS -.-> QUAT
    INS -.-> GJ2

    %% Inter-package calls
    BAERO -.-> TBL
    TB -.-> EO
```

> **Tip:** In GitHub / VS Code Markdown preview, the Mermaid diagram renders interactively. The `──►` solid arrows trace the vertical inheritance chain, while `- -►` arrows show runtime/compile-time dependencies (`TVCActuator`, `ThrottleActuator`, `IMUSensor`, `GPSSensor`, `PropellantSlosh`, `FlexBody`, `Vehicle`, `Environment`, `Math`).

## Compiled Targets (`sim/py/build_plants.py`)

| Build Target (`short`) | Source Model | States | Inputs | Purpose |
|---|---|---:|---:|---|
| `rocket` | `RocketModel.Plant.RocketPlant6DOF` | 14 | 9 | NESC Case 17, open-loop ascent, 8 h `DOP853` orbit, C99 HIL, JAX RL |
| `autonomous_rocket` | `RocketPlant6DOF(enable_tvc/imu/gps=true)` *(inline)* | 25 | 26 | Closed-loop GNC ascent (TVC + LN-200S IMU + TR-2S GPS) |
| `two_stage_lv_rocket` | `RocketPlant6DOF(Vehicle=VehicleTwoStageLV, all enable_*=true)` *(inline)* | 42 | 27 | Two-stage LOX/RP-1 TwoStageLV-class rocket with throttle, slosh, and flex |
| `sphere` | `RocketModel.Plant.PassiveSphere6DOF` | 13 | 0 | NESC Atmos 01, 04–10 |
| `brick` | `RocketModel.Plant.PassiveBrick6DOF` | 13 | 0 | NESC Atmos 02–03 (rotational damping) |
| `orbital` | `RocketModel.Plant.OrbitalSpacecraft6DOF` | 13 | 6 | All 26 NESC Orbit 02–11 scenarios |
| `rocketpy` | `RocketModel.Plant.RocketPyPlant6DOF` | 13 | 7 | RocketPy real-flight validation & OpenMP Monte Carlo |
| `ins` | `RocketModel.Navigation.StrapdownINS` | 16 | 6 | Strapdown INS ODE & CasADi AD Jacobians for `controller/gnc_c/` |

## `RocketModel.Constants` Consumers

Imported directly by: `Math.Quat`, `Environment.{EarthOrientation, Geodesy, GravityHarmonics, GravityJ2, ThermosphereMET, ThirdBodyEphemeris, USStandardAtmosphere1976}`, `Vehicle.{Aero, Propulsion}`, `Hardware.{IMUSensor, TVCActuator}`, `Dynamics.{PropellantSlosh, FlexBody}`, `Navigation.StrapdownINS`, and `Plant.{CoreRigidBody6DOF, EarthAtmosphereBase6DOF, OrbitalSpacecraft6DOF}`.

*(Not importing `Constants`: `Vehicle.{MassProperties, Table1D, BarrowmanAero}`, `Hardware.{GPSSensor, ThrottleActuator}`, and plant subclasses that inherit `Constants` transitively.)*

> **TwoStageLV tuning note:** `VehicleTwoStageLV` S1 vacuum thrust is 248 kN (raised from 224 kN); see `docs/flex_slosh_plan.md` §4 for measured ascent results. Slosh/flex/throttle are off in the NESC builds (14/25 states).
