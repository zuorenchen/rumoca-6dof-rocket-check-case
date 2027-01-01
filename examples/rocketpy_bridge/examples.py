"""Construct official RocketPy example Rocket/Environment objects and load measured ascent CSVs."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rocketpy import Environment, Flight, Function, Rocket, SolidMotor
from rocketpy.stochastic import (
    StochasticEnvironment,
    StochasticFlight,
    StochasticNoseCone,
    StochasticRailButtons,
    StochasticRocket,
    StochasticSolidMotor,
    StochasticTail,
    StochasticTrapezoidalFins,
)

from rocket_params import G0_STD

from ._common import FT2M
from .fetch_examples import ROCKETPY_REF_DIR, fetch_rocketpy_examples


@dataclass
class MeasuredAscent:
    """Real onboard ascent telemetry sliced strictly up to apogee."""

    t: np.ndarray
    alt_agl: np.ndarray
    vz: np.ndarray | None = None
    az: np.ndarray | None = None
    gnss_t: np.ndarray | None = None
    gnss_lat: np.ndarray | None = None
    gnss_lon: np.ndarray | None = None


@dataclass
class RocketPyFlightCase:
    """Official RocketPy flight case paired with measured ascent telemetry."""

    key: str
    name: str
    rocket: Rocket
    environment: Environment
    rail_length: float
    inclination: float
    heading: float
    measured: MeasuredAscent
    air_brakes_schedule: Callable[[float], float] | None = None
    coast_knots: tuple[float, ...] = ()


def _ensure_data(ref_dir: Path) -> Path:
    if (
        not (ref_dir / "data" / "rockets" / "camoes" / "flight_data.csv").exists()
        or not (ref_dir / "data" / "rockets" / "calisto" / "powerOffDragCurve.csv").exists()
    ):
        fetch_rocketpy_examples(dest_root=ref_dir)
    return ref_dir


def _set_reanalysis(env: Environment, nc_path: Path) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        env.set_atmospheric_model(type="Reanalysis", file=str(nc_path), dictionary="ECMWF")


def _load_dedup_drag_function(csv_path: Path, label: str = "Drag Coefficient") -> Function:
    """Load a 2-column `(Mach, CD)` CSV into a `Function`, averaging duplicate Mach knots."""
    raw = np.loadtxt(csv_path, delimiter=",")
    uniq_x, inv = np.unique(raw[:, 0], return_inverse=True)
    if uniq_x.size == raw.shape[0]:
        pts = raw
    else:
        avg_y = np.bincount(inv, weights=raw[:, 1]) / np.bincount(inv)
        pts = np.column_stack([uniq_x, avg_y])
    return Function(pts, "Mach Number", label, "linear", "constant")


def build_bella_lui(ref_dir: Path = ROCKETPY_REF_DIR) -> RocketPyFlightCase:
    """EPFL Bella Lui (2020) — AeroTech K828FJ, 3 fins + tail, ERA5 wind."""
    d = _ensure_data(ref_dir) / "data"
    env = Environment(gravity=9.81, latitude=47.213476, longitude=9.003336, date=(2020, 2, 22, 13), elevation=407)
    _set_reanalysis(env, d / "weather" / "bella_lui_weather_data_ERA5.nc")
    env.max_expected_height = 1000

    k828fj = SolidMotor(
        thrust_source=str(d / "motors" / "aerotech" / "AeroTech_K828FJ.eng"),
        burn_time=2.43,
        dry_mass=0.001,
        dry_inertia=(0, 0, 0),
        center_of_dry_mass_position=0.3,
        grains_center_of_mass_position=0.3,
        grain_number=3,
        grain_separation=0.003,
        grain_density=782.4,
        grain_outer_radius=85.598 / 2000.0,
        grain_initial_inner_radius=0.033147,
        grain_initial_height=0.1524,
        nozzle_radius=0.04445,
        throat_radius=0.0214376,
        interpolation_method="linear",
        nozzle_position=0.0,
        coordinate_system_orientation="nozzle_to_combustion_chamber",
    )

    rocket = Rocket(
        radius=156.0 / 2000.0,
        mass=18.227 - 0.001,
        inertia=(0.78267, 0.78267, 0.064244),
        power_off_drag=0.43,
        power_on_drag=0.43,
        center_of_mass_without_motor=0.0,
    )
    rocket.set_rail_buttons(0.1, -0.5)
    rocket.add_motor(motor=k828fj, position=-1.1356)
    rocket.add_nose(length=0.242, kind="tangent", position=1.3 + 0.242)
    rocket.add_trapezoidal_fins(3, span=0.200, root_chord=0.280, tip_chord=0.125, position=-0.75)
    rocket.add_tail(top_radius=156.0 / 2000.0, bottom_radius=135.0 / 2000.0, length=0.050, position=-1.0856)

    cd_pts = [
        (0.01, 0.51),
        (0.02, 0.46),
        (0.04, 0.43),
        (0.28, 0.43),
        (0.29, 0.44),
        (0.45, 0.44),
        (0.49, 0.46),
    ]
    rocket.power_off_drag = Function(cd_pts, "Mach Number", "Drag Coefficient with Power Off", "linear", "constant")
    rocket.power_on_drag = Function(cd_pts, "Mach Number", "Drag Coefficient with Power On", "linear", "constant")

    raw = np.loadtxt(d / "rockets" / "EPFL_Bella_Lui" / "bella_lui_flight_data_filtered.csv", delimiter=",", skiprows=1, usecols=(2, 3, 4))
    raw = raw[:573]
    idx_apo = int(np.argmax(raw[:, 1]))
    measured = MeasuredAscent(t=raw[: idx_apo + 1, 0], alt_agl=raw[: idx_apo + 1, 1], vz=raw[: idx_apo + 1, 2])
    return RocketPyFlightCase(
        key="bella_lui",
        name="EPFL Bella Lui (2020)",
        rocket=rocket,
        environment=env,
        rail_length=4.2,
        inclination=89.0,
        heading=45.0,
        measured=measured,
    )


def build_ndrt_2020(ref_dir: Path = ROCKETPY_REF_DIR) -> RocketPyFlightCase:
    """Notre Dame NDRT (2020) — Cesaroni L1395, `nose_to_tail` orientation, 4 swept fins + transition."""
    d = _ensure_data(ref_dir) / "data"
    env = Environment(gravity=9.81, latitude=41.775447, longitude=-86.572467, date=(2020, 2, 23, 16), elevation=206)
    _set_reanalysis(env, d / "weather" / "ndrt_2020_weather_data_ERA5.nc")
    env.max_expected_height = 2500

    motor_l1395 = SolidMotor(
        thrust_source=str(d / "motors" / "cesaroni" / "Cesaroni_4895L1395-P.eng"),
        burn_time=3.433,
        dry_mass=1.848,
        dry_inertia=(0, 0, 0),
        center_of_dry_mass_position=-0.35,
        grains_center_of_mass_position=-0.35,
        grain_number=5,
        grain_separation=0.003,
        grain_density=1519.708,
        grain_outer_radius=0.033,
        grain_initial_inner_radius=0.015,
        grain_initial_height=0.12,
        nozzle_radius=0.02475,
        throat_radius=0.01075,
        interpolation_method="linear",
        nozzle_position=0.0,
        coordinate_system_orientation="combustion_chamber_to_nozzle",
    )

    rocket = Rocket(
        radius=0.1015,
        mass=18.998,
        inertia=(73.316, 73.316, 0.15982),
        power_off_drag=0.44,
        power_on_drag=0.44,
        center_of_mass_without_motor=1.3,
        coordinate_system_orientation="nose_to_tail",
    )
    rocket.set_rail_buttons(1.5, 2.0, 45.0)
    rocket.add_motor(motor=motor_l1395, position=3.391)
    rocket.add_nose(length=0.610, kind="tangent", position=0.0)
    rocket.add_trapezoidal_fins(
        4,
        span=0.165,
        root_chord=0.152,
        tip_chord=0.0762,
        position=3.050,
        sweep_angle=13.0,
        radius=0.0775,
    )
    rocket.add_tail(top_radius=0.1015, bottom_radius=0.0775, length=0.127, position=1.2)

    raw = np.loadtxt(d / "rockets" / "NDRT_2020" / "ndrt_2020_flight_data.csv", delimiter=",", skiprows=1, usecols=(3, 4))
    alt_m = raw[:, 1] * FT2M
    idx_apo = int(np.argmax(alt_m))
    measured = MeasuredAscent(t=raw[: idx_apo + 1, 0], alt_agl=alt_m[: idx_apo + 1])
    return RocketPyFlightCase(
        key="ndrt_2020",
        name="Notre Dame NDRT (2020)",
        rocket=rocket,
        environment=env,
        rail_length=3.353,
        inclination=90.0,
        heading=181.0,
        measured=measured,
    )


def build_cavour(ref_dir: Path = ROCKETPY_REF_DIR) -> RocketPyFlightCase:
    """PoliTo Cavour (EuRoC 2023) — Cesaroni L995, Mach-dependent RASAero II drag curves."""
    d = _ensure_data(ref_dir) / "data"
    env = Environment(gravity=G0_STD, latitude=39.388692, longitude=-8.287814, date=(2023, 10, 13, 13), elevation=150)
    _set_reanalysis(env, d / "weather" / "euroc_2023_all_windows.nc")
    env.max_expected_height = 4000

    motor = SolidMotor(
        thrust_source=str(d / "motors" / "cesaroni" / "Cesaroni_3618L995-P.eng"),
        burn_time=3.8,
        dry_mass=0.0,
        dry_inertia=(0, 0, 0),
        center_of_dry_mass_position=1.1994,
        grains_center_of_mass_position=0.19966000000000006,
        grain_number=3,
        grain_separation=0.001,
        grain_density=1653.53,
        grain_outer_radius=0.0325,
        grain_initial_inner_radius=0.011375,
        grain_initial_height=0.13244,
        nozzle_radius=0.0335,
        throat_radius=0.0114,
        nozzle_position=0.0,
        coordinate_system_orientation="nozzle_to_combustion_chamber",
    )

    rocket = Rocket(
        radius=0.052,
        mass=8.219,
        inertia=(4.449, 4.449, 0.014634),
        power_off_drag=_load_dedup_drag_function(
            d / "rockets" / "polito" / "drag_coefficient_power_off.csv",
            "Drag Coefficient with Power Off",
        ),
        power_on_drag=_load_dedup_drag_function(
            d / "rockets" / "polito" / "drag_coefficient_power_on.csv",
            "Drag Coefficient with Power On",
        ),
        center_of_mass_without_motor=1.1994,
    )
    rocket.set_rail_buttons(1.0954, 0.005400000000000071)
    rocket.add_motor(motor=motor, position=0.0)
    rocket.add_nose(length=0.52, kind="vonKarman", position=2.7224)
    rocket.add_trapezoidal_fins(4, span=0.1, root_chord=0.2, tip_chord=0.07, position=0.2104)

    raw = np.loadtxt(d / "rockets" / "polito" / "altimeter_cavour.csv", delimiter=",", skiprows=1)
    idx_apo = int(np.argmax(raw[:, 1]))
    sl = slice(0, idx_apo + 1)
    # Match official RocketPy cavour_flight_sim.ipynb benchmark (altitude[m] and velocity[m/s])
    measured = MeasuredAscent(
        t=raw[sl, 0],
        alt_agl=raw[sl, 1],
        vz=raw[sl, 2],
    )
    return RocketPyFlightCase(
        key="cavour",
        name="PoliTo Cavour (EuRoC 2023)",
        rocket=rocket,
        environment=env,
        rail_length=12.0,
        inclination=84.0,
        heading=133.0,
        measured=measured,
    )


def build_camoes(ref_dir: Path = ROCKETPY_REF_DIR) -> RocketPyFlightCase:
    """Técnico Camões (EuRoC 2023) — custom M motor, recorded AirBrakes actuation via F_aero_ext_bx, GNSS track."""
    d = _ensure_data(ref_dir) / "data"
    env = Environment(gravity=G0_STD, date=(2023, 10, 14, 14), latitude=39.3900032043457, longitude=-8.2895383834838, elevation=107)
    _set_reanalysis(env, d / "weather" / "euroc_2023_all_windows.nc")
    env.max_expected_height = 4000

    motor = SolidMotor(
        thrust_source=str(d / "rockets" / "camoes" / "thrust_source.csv"),
        burn_time=3.72,
        dry_mass=0.0,
        dry_inertia=(0, 0, 0),
        center_of_dry_mass_position=0.0,
        grains_center_of_mass_position=-0.7566,
        grain_number=6,
        grain_separation=0.005,
        grain_density=1637.0,
        grain_outer_radius=0.045,
        grain_initial_inner_radius=0.015,
        grain_initial_height=0.15,
        nozzle_radius=0.034,
        throat_radius=0.0135,
        nozzle_position=-1.3346,
        coordinate_system_orientation="nozzle_to_combustion_chamber",
    )

    rocket = Rocket(
        radius=0.0715,
        mass=22.8,
        inertia=(16.2, 16.2, 0.066),
        power_off_drag=_load_dedup_drag_function(
            d / "rockets" / "camoes" / "drag_coefficient_power_off.csv",
            "Drag Coefficient with Power Off",
        ),
        power_on_drag=_load_dedup_drag_function(
            d / "rockets" / "camoes" / "drag_coefficient_power_on.csv",
            "Drag Coefficient with Power On",
        ),
        center_of_mass_without_motor=0.0,
    )
    rocket.set_rail_buttons(0.5, 0.2)
    rocket.add_motor(motor=motor, position=0.0)
    rocket.add_nose(length=0.455, kind="vonKarman", position=1.1884)
    rocket.add_trapezoidal_fins(4, span=0.155, root_chord=0.185, tip_chord=0.15, position=-1.0866)
    rocket.add_tail(top_radius=0.0715, bottom_radius=0.037, length=0.048, position=-1.2866)

    act_data = np.loadtxt(d / "rockets" / "camoes" / "actuation.csv", delimiter=",")
    _, uniq_idx = np.unique(act_data[:, 0], return_index=True)
    act_t = act_data[uniq_idx, 0]
    act_deploy = act_data[uniq_idx, 1]
    # Airbrakes stay retracted (0.0) until first nonzero actuation command (t = 3.8 s, post-burnout)
    first_on_idx = int(np.argmax(act_deploy > 0.0))
    t_ab_on = float(act_t[first_on_idx])
    t_ab_off = float(act_t[-1])
    act_t_active = act_t[first_on_idx:]
    act_u_active = act_deploy[first_on_idx:]

    def air_brakes_schedule(t: float) -> float:
        if t < t_ab_on or t >= t_ab_off:
            return 0.0
        return float(np.interp(t, act_t_active, act_u_active))

    def _actuation_controller(time, sampling_rate, state, state_history, observed_variables, air_brakes):
        air_brakes.deployment_level = air_brakes_schedule(float(time))
        return time, air_brakes.deployment_level

    rocket.add_air_brakes(
        drag_coefficient_curve=str(d / "rockets" / "camoes" / "drag_airbrakes.csv"),
        controller_function=_actuation_controller,
        sampling_rate=10,
        reference_area=None,
        clamp=True,
        override_rocket_drag=True,
        name="Air Brakes",
    )

    raw = np.loadtxt(d / "rockets" / "camoes" / "flight_data.csv", delimiter=",", skiprows=1)
    raw = raw[raw[:, 0] >= 0.0]
    idx_apo = int(np.argmax(raw[:, 1]))
    t_apo = float(raw[idx_apo, 0])
    sl = slice(0, idx_apo + 1)

    gnss = np.loadtxt(d / "rockets" / "camoes" / "gnss_flight.csv", delimiter=",", skiprows=1)
    gnss = gnss[(gnss[:, 0] >= 0.0) & (gnss[:, 0] <= t_apo)]

    measured = MeasuredAscent(
        t=raw[sl, 0],
        alt_agl=raw[sl, 1],
        az=raw[sl, 2],
        gnss_t=gnss[:, 0],
        gnss_lat=gnss[:, 1],
        gnss_lon=gnss[:, 2],
    )
    return RocketPyFlightCase(
        key="camoes",
        name="Técnico Camões (EuRoC 2023)",
        rocket=rocket,
        environment=env,
        rail_length=12.0,
        inclination=84.0,
        heading=133.0,
        measured=measured,
        air_brakes_schedule=air_brakes_schedule,
        coast_knots=(t_ab_on, t_ab_off),
    )


def build_all_examples(ref_dir: Path = ROCKETPY_REF_DIR) -> list[RocketPyFlightCase]:
    """Return all four official RocketPy ascent validation cases."""
    return [
        build_bella_lui(ref_dir),
        build_ndrt_2020(ref_dir),
        build_cavour(ref_dir),
        build_camoes(ref_dir),
    ]


@dataclass
class CalistoMonteCarloBundle:
    """RocketPy's official Calisto Monte Carlo example configured for ascent-only CPU benchmarking."""

    environment: Environment
    motor: SolidMotor
    rocket: Rocket
    nominal_flight: Flight
    stochastic_env: StochasticEnvironment
    stochastic_rocket: StochasticRocket
    stochastic_flight: StochasticFlight
    rail_length: float
    inclination_mean: float
    inclination_std: float
    heading_mean: float
    heading_std: float


def build_calisto_monte_carlo(ref_dir: Path = ROCKETPY_REF_DIR) -> CalistoMonteCarloBundle:
    """Build RocketPy's official Calisto `monte_carlo_class_usage.ipynb` case (no parachutes, offline wind)."""
    d = _ensure_data(ref_dir) / "data"
    env = Environment(latitude=39.389700, longitude=-8.288964, elevation=113, date=(2023, 10, 14, 14))
    # Deterministic offline wind profile at the Portugal site (avoids GEFS network access and
    # RocketPy 1.14.0's StochasticEnvironment Reanalysis ensemble_member AttributeError).
    env.set_atmospheric_model(
        type="custom_atmosphere",
        wind_u=[(113, 3.0), (1000, 6.0), (4000, 12.0)],
        wind_v=[(113, -1.5), (1000, -3.0), (4000, -5.0)],
    )

    motor = SolidMotor(
        thrust_source=str(d / "motors" / "cesaroni" / "Cesaroni_M1670.eng"),
        dry_mass=1.815,
        dry_inertia=(0.125, 0.125, 0.002),
        nozzle_radius=33 / 1000,
        grain_number=5,
        grain_density=1815,
        grain_outer_radius=33 / 1000,
        grain_initial_inner_radius=15 / 1000,
        grain_initial_height=120 / 1000,
        grain_separation=5 / 1000,
        grains_center_of_mass_position=0.397,
        center_of_dry_mass_position=0.317,
        nozzle_position=0,
        burn_time=3.9,
        throat_radius=11 / 1000,
        coordinate_system_orientation="nozzle_to_combustion_chamber",
    )

    rocket = Rocket(
        radius=127 / 2000,
        mass=14.426,
        inertia=(6.321, 6.321, 0.034),
        power_off_drag=str(d / "rockets" / "calisto" / "powerOffDragCurve.csv"),
        power_on_drag=str(d / "rockets" / "calisto" / "powerOnDragCurve.csv"),
        center_of_mass_without_motor=0,
        coordinate_system_orientation="tail_to_nose",
    )
    rail_buttons = rocket.set_rail_buttons(
        upper_button_position=0.0818,
        lower_button_position=-0.618,
        angular_position=45,
    )
    rocket.add_motor(motor, position=-1.255)
    nose_cone = rocket.add_nose(length=0.55829, kind="vonKarman", position=1.278)
    fin_set = rocket.add_trapezoidal_fins(
        n=4,
        root_chord=0.120,
        tip_chord=0.060,
        span=0.110,
        position=-1.04956,
        cant_angle=0.5,
        airfoil=(str(d / "airfoils" / "NACA0012-radians.txt"), "radians"),
    )
    tail = rocket.add_tail(top_radius=0.0635, bottom_radius=0.0435, length=0.060, position=-1.194656)

    rail_length = 5.0
    nominal_flight = Flight(
        rocket=rocket,
        environment=env,
        rail_length=rail_length,
        inclination=84.0,
        heading=133.0,
        terminate_on_apogee=True,
    )

    stochastic_env = StochasticEnvironment(
        environment=env,
        wind_velocity_x_factor=(1.0, 0.15),
        wind_velocity_y_factor=(1.0, 0.15),
    )
    stochastic_motor = StochasticSolidMotor(
        solid_motor=motor,
        burn_start_time=(0, 0.1, "binomial"),
        grains_center_of_mass_position=0.001,
        grain_density=50,
        grain_separation=1 / 1000,
        grain_initial_height=1 / 1000,
        grain_initial_inner_radius=0.375 / 1000,
        grain_outer_radius=0.375 / 1000,
        total_impulse=(6500, 1000),
        throat_radius=0.5 / 1000,
        nozzle_radius=0.5 / 1000,
        nozzle_position=0.001,
    )
    stochastic_rocket = StochasticRocket(
        rocket=rocket,
        radius=0.0127 / 2000,
        mass=(15.426, 0.5, "normal"),
        inertia_11=(6.321, 0),
        inertia_22=0.01,
        inertia_33=0.01,
        center_of_mass_without_motor=0,
    )
    stochastic_rocket.add_motor(stochastic_motor, position=0.001)
    stochastic_rocket.add_nose(StochasticNoseCone(nosecone=nose_cone, length=0.001), position=(1.134, 0.001))
    stochastic_rocket.add_trapezoidal_fins(
        StochasticTrapezoidalFins(trapezoidal_fins=fin_set, root_chord=0.0005, tip_chord=0.0005, span=0.0005),
        position=(0.001, "normal"),
    )
    stochastic_rocket.add_tail(StochasticTail(tail=tail, top_radius=0.001, bottom_radius=0.001, length=0.001))
    stochastic_rocket.set_rail_buttons(
        StochasticRailButtons(rail_buttons=rail_buttons, buttons_distance=0.001),
        lower_button_position=(0.001, "normal"),
    )
    inc_mean, inc_std = 84.7, 1.0
    hdg_mean, hdg_std = 53.0, 2.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        stochastic_flight = StochasticFlight(
            flight=nominal_flight,
            inclination=(inc_mean, inc_std),
            heading=(hdg_mean, hdg_std),
        )

    return CalistoMonteCarloBundle(
        environment=env,
        motor=motor,
        rocket=rocket,
        nominal_flight=nominal_flight,
        stochastic_env=stochastic_env,
        stochastic_rocket=stochastic_rocket,
        stochastic_flight=stochastic_flight,
        rail_length=rail_length,
        inclination_mean=inc_mean,
        inclination_std=inc_std,
        heading_mean=hdg_mean,
        heading_std=hdg_std,
    )
