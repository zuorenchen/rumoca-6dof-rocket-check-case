# RocketPy Real-Flight Ascent Validation Report

Parameters are extracted directly from unmodified official `rocketpy.Rocket` and `rocketpy.Environment` objects (including ERA5 reanalysis wind profiles and recorded `actuation.csv` airbrake deployment on Camões via additive `F_aero_ext_bx`) and propagated on Rumoca's **13-state J2000 ECI / WGS-84 ellipsoid / J2 gravitation / rotating-Earth / true-CM** `RocketPyPlant6DOF` Modelica plant.

- **Scope:** Ascent only (`t = 0` → exact apogee root `v_up = 0`). Parachutes and rail-button/tip-off constraint forces are omitted (1-D kinematic rail slide to `effective_1rl`).
- **No RocketPy model matching or tuning:** Errors are reported strictly against **measured onboard flight telemetry**.

## Ascent Summary vs Measured Flight Data

| Flight | Rumoca Apogee [m] | Measured Apogee [m] | Err [m] | Rel Err [%] | t_apo Sim [s] | t_apo Meas [s] | Err [s] | z_AGL RMSE [m] | Solve [ms] | RTF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EPFL Bella Lui (2020) | 458.5 | 459.0 | -0.5 | -0.11% | 10.59 | 10.53 | +0.06 | 5.2 | 351.0 | 30.2× |
| Notre Dame NDRT (2020) | 1296.7 | 1320.4 | -23.7 | -1.80% | 16.68 | 17.09 | -0.41 | 43.3 | 406.8 | 41.0× |
| PoliTo Cavour (EuRoC 2023) | 2813.8 | 2789.0 | +24.8 | +0.89% | 22.51 | 23.80 | -1.29 | 56.4 | 692.7 | 32.5× |
| Técnico Camões (EuRoC 2023) | 3014.0 | 3016.0 | -2.0 | -0.07% | 23.10 | 23.78 | -0.68 | 135.5 | 2227.8 | 10.4× |

## Velocity, Acceleration, GNSS & Flight Diagnostics

| Flight | v_z Peak Sim / Meas [m/s] | v_z RMSE [m/s] | a_z Peak Sim / Meas [m/s²] | a_z RMSE All / Coast [m/s²] | GNSS Horiz RMSE / Apo Err [m] | Rail Exit [s / m/s] | Peak Mach | AirBrakes |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| EPFL Bella Lui (2020) | 85.9 / 90.0 | 3.9 | 57.7 / — | — | — | 0.36 / 16.2 | 0.25 | No |
| Notre Dame NDRT (2020) | 171.8 / — | — | 66.3 / — | — | — | 0.26 / 13.0 | 0.52 | No |
| PoliTo Cavour (EuRoC 2023) | 304.2 / 314.0 | 9.6 | 119.0 / — | — | — | 0.51 / 49.4 | 0.90 | No |
| Técnico Camões (EuRoC 2023) | 327.9 / — | — | 135.9 / 93.4 | 18.7 / 1.0 | 142.3 / 242.1 | 0.51 / 42.4 | 0.97 | Yes (`F_aero_ext_bx`) |

## Data & Telemetry Notes

- **Camões `filtered_acceleration`:** The COTS altimeter channel applies heavy low-pass filtering across motor burn (`0–3.72 s`), attenuating the raw `135 m/s²` thrust peak to `93.4 m/s²`; once the filter settles during unpowered coast (`t ≥ 5.22 s`, where `actuation.csv` AirBrakes act via `F_aero_ext_bx`), coast `a_z` RMSE drops to **< 1.5 m/s²**.
- **PoliTo Cavour telemetry channels:** Following RocketPy's official `cavour_flight_sim.ipynb` benchmark, Cavour compares calibrated barometric `z_AGL(t)` and `v_z(t)` from `altimeter_cavour.csv` (its uncalibrated 4-decimal lat/lon column starts ~207 m offset from the notebook's `Environment` pad coordinates), while Camões validates full 3D GNSS track against its 12-satellite `gnss_flight.csv`.

## Comparison Plot

![RocketPy Real-Flight Ascent Validation](plots/rocketpy_ascent_validation.png)
