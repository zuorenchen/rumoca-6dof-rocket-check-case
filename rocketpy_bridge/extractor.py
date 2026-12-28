"""Extract SI parameter vectors and metadata from RocketPy Rocket & Environment objects."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

N_ENV = 64
N_MOT_MASS = 64
N_MOT_THRUST = 128
N_MACH = 32
MAX_SURFACES = 6


@dataclass
class RocketPyExtractedParams:
    """Compiled-plant parameter dictionary plus launch/airbrake metadata."""

    params: dict[str, float | np.ndarray]
    effective_1rl_m: float
    rail_button_phi_rad: float
    burn_start_s: float
    burn_end_s: float
    lat_deg: float
    lon_deg: float
    elevation_m: float
    rocket_area_m2: float
    csys: int
    air_brakes: tuple[Any, ...]
    surface_names: tuple[str, ...]


def _eval_func(fn: Any, x: float) -> float:
    """Evaluate a RocketPy Function or numeric scalar at `x`."""
    if callable(fn):
        if hasattr(fn, "get_value_opt"):
            return float(fn.get_value_opt(float(x)))
        return float(fn(float(x)))
    return float(fn)


def _func_1d_bounds(fn: Any) -> tuple[float, float] | None:
    """Return `(x_min, x_max)` for an array-backed 1-D RocketPy Function, or `None`."""
    src = getattr(fn, "source", None)
    if isinstance(src, np.ndarray) and src.ndim == 2 and src.shape[0] >= 2 and src.shape[1] == 2:
        return float(np.min(src[:, 0])), float(np.max(src[:, 0]))
    return None


def _eval_func_clamped(fn: Any, x: float) -> float:
    """Evaluate a RocketPy Function clamped to its tabulated 1-D domain when array-backed."""
    x_eval = float(x)
    bounds = _func_1d_bounds(fn)
    if bounds is not None:
        x_eval = min(max(x_eval, bounds[0]), bounds[1])
    return _eval_func(fn, x_eval)


def _eval_func_2d(fn: Any, x: float, y: float) -> float:
    if hasattr(fn, "get_value_opt"):
        return float(fn.get_value_opt(float(x), float(y)))
    return float(fn(float(x), float(y)))


def _repair_nonfinite_or_spike(arr: np.ndarray, limit: float = 1.0e6) -> np.ndarray:
    """Interpolate across any non-finite (`NaN`/`Inf`) or extreme singularity entries."""
    out = arr.astype(np.float64).copy()
    bad = (~np.isfinite(out)) | (np.abs(out) > limit)
    if np.any(bad) and not np.all(bad):
        idx = np.arange(out.size, dtype=np.float64)
        out[bad] = np.interp(idx[bad], idx[~bad], out[~bad])
    elif np.all(bad):
        out[:] = 0.0
    return out


def _inertia_cdm_rp_to_cm_aero(I_cdm_obj: Any, mass_kg: float, z_cm_rp: float) -> np.ndarray:
    """Shift RocketPy inertia tensor from CDM to CM and permute B_rp -> B_aero.

    RocketPy body frame B_rp has +z_rp nose, +x_rp, +y_rp.
    Aerospace body frame B_aero has (x_b, y_b, z_b) = (z_rp, x_rp, y_rp) (det = +1).
    Returns [Ixx, Iyy, Izz, Ixy, Ixz, Iyz] in B_aero.
    """
    I_cdm = np.array(
        [[float(I_cdm_obj[i, j]) for j in range(3)] for i in range(3)],
        dtype=np.float64,
    )
    I_cm = I_cdm.copy()
    I_cm[0, 0] -= mass_kg * z_cm_rp * z_cm_rp
    I_cm[1, 1] -= mass_kg * z_cm_rp * z_cm_rp
    return np.array(
        [
            I_cm[2, 2],  # Ixx
            I_cm[0, 0],  # Iyy
            I_cm[1, 1],  # Izz
            I_cm[2, 0],  # Ixy
            I_cm[2, 1],  # Ixz
            I_cm[0, 1],  # Iyz
        ],
        dtype=np.float64,
    )


def _compute_effective_1rl(rocket: Any, rail_length: float) -> float:
    """Match RocketPy's effective rail length from nozzle to upper rail button."""
    if rail_length <= 0.0:
        return 0.0
    nozzle = float(rocket.nozzle_position)
    rail_buttons = getattr(rocket, "rail_buttons", ())
    if rail_buttons:
        rb = rail_buttons[0]
        upper_btn = float(rb.component.buttons_distance) * int(rocket._csys) + float(rb.position.z)
        return max(0.0, float(rail_length) - abs(nozzle - upper_btn))
    return float(rail_length)


def _compute_rail_button_phi_rad(rocket: Any) -> float:
    """Match RocketPy `Flight.__init_flight_state` initial bank angle from rail buttons."""
    rail_buttons = getattr(rocket, "rail_buttons", ())
    if not rail_buttons:
        return 0.0
    ang_rad = float(getattr(rail_buttons[0].component, "angular_position_rad", 0.0) or 0.0)
    if int(rocket._csys) == 1:
        return ang_rad
    return (2.0 * math.pi - ang_rad) % (2.0 * math.pi)


def extract_rocketpy_params(
    rocket: Any,
    environment: Any,
    rail_length: float = 0.0,
    mach_max: float = 2.0,
    use_spherical_earth: bool = False,
    gravity_j2_scale: float = 1.0,
) -> RocketPyExtractedParams:
    """Extract all SI parameter arrays and metadata for `RocketPyPlant6DOF`."""
    if mach_max <= 0.0:
        raise ValueError(f"mach_max must be positive, got {mach_max}")

    # 1. Environment profile (64 uniform altitude knots over [elevation, env_alt_max])
    elev_m = float(environment.elevation)
    env_alt_min = elev_m
    max_exp = float(getattr(environment, "max_expected_height", 0.0) or 0.0)
    env_alt_max = max(max_exp, env_alt_min + 5000.0)
    rho_bounds = _func_1d_bounds(environment.density)
    if rho_bounds is not None:
        # Stay inside tabulated reanalysis/sounding ceiling (US76 fallback applies above env_alt_max)
        env_alt_max = min(env_alt_max, rho_bounds[1])
        if env_alt_max <= env_alt_min + 10.0:
            env_alt_max = max(rho_bounds[1], env_alt_min + 100.0)

    alt_grid = np.linspace(env_alt_min, env_alt_max, N_ENV)
    env_inv_dalt = float(N_ENV - 1) / (env_alt_max - env_alt_min)
    env_T_tab = _repair_nonfinite_or_spike(
        np.array([_eval_func_clamped(environment.temperature, h) for h in alt_grid], dtype=np.float64)
    )
    env_P_tab = _repair_nonfinite_or_spike(
        np.array([_eval_func_clamped(environment.pressure, h) for h in alt_grid], dtype=np.float64)
    )
    env_rho_tab = _repair_nonfinite_or_spike(
        np.array([_eval_func_clamped(environment.density, h) for h in alt_grid], dtype=np.float64)
    )
    env_a_tab = _repair_nonfinite_or_spike(
        np.array([_eval_func_clamped(environment.speed_of_sound, h) for h in alt_grid], dtype=np.float64)
    )
    # RocketPy wind_velocity_x is eastward (+E), wind_velocity_y is northward (+N)
    env_we_tab = _repair_nonfinite_or_spike(
        np.array([_eval_func_clamped(environment.wind_velocity_x, h) for h in alt_grid], dtype=np.float64)
    )
    env_wn_tab = _repair_nonfinite_or_spike(
        np.array([_eval_func_clamped(environment.wind_velocity_y, h) for h in alt_grid], dtype=np.float64)
    )

    # 2. Motor & time-varying mass, CM, and CM-referenced inertia
    motor = rocket.motor
    burn_start_s = float(motor.burn_time[0])
    burn_end_s = float(motor.burn_time[1])
    burn_dt = max(burn_end_s - burn_start_s, 1.0e-6)
    mot_inv_dt = float(N_MOT_MASS - 1) / burn_dt
    mot_inv_dt128 = float(N_MOT_THRUST - 1) / burn_dt

    t128 = np.linspace(burn_start_s, burn_end_s, N_MOT_THRUST)
    t64 = np.linspace(burn_start_s, burn_end_s, N_MOT_MASS)

    mot_thrust_tab = _repair_nonfinite_or_spike(
        np.array([max(0.0, _eval_func(motor.thrust, t)) for t in t128], dtype=np.float64)
    )
    mot_mdot_tab = _repair_nonfinite_or_spike(
        np.array([max(0.0, -_eval_func(motor.total_mass_flow_rate, t)) for t in t128], dtype=np.float64)
    )

    mot_mass_tab = np.array([_eval_func(rocket.total_mass, t) for t in t64], dtype=np.float64)
    # RocketPy com_to_cdm_function runs CM -> CDM, so negate for CM wrt CDM along +x_b nose
    mot_xcm_tab = np.array([-_eval_func(rocket.com_to_cdm_function, t) for t in t64], dtype=np.float64)

    inertias = np.zeros((N_MOT_MASS, 6), dtype=np.float64)
    for k, t in enumerate(t64):
        I_cdm = rocket.get_inertia_tensor_at_time(float(t))
        inertias[k] = _inertia_cdm_rp_to_cm_aero(I_cdm, mot_mass_tab[k], mot_xcm_tab[k])

    mot_Ixx_cm_tab = inertias[:, 0]
    mot_Iyy_cm_tab = inertias[:, 1]
    mot_Izz_cm_tab = inertias[:, 2]
    mot_Ixy_cm_tab = inertias[:, 3]
    mot_Ixz_cm_tab = inertias[:, 4]
    mot_Iyz_cm_tab = inertias[:, 5]

    mot_Idot_xx_tab = np.gradient(mot_Ixx_cm_tab, t64) if burn_dt > 1.0e-5 else np.zeros(N_MOT_MASS)
    mot_Idot_yy_tab = np.gradient(mot_Iyy_cm_tab, t64) if burn_dt > 1.0e-5 else np.zeros(N_MOT_MASS)
    mot_Idot_zz_tab = np.gradient(mot_Izz_cm_tab, t64) if burn_dt > 1.0e-5 else np.zeros(N_MOT_MASS)

    # Nozzle & eccentricity parameters (negate nozzle_to_cdm, permute eccentricities B_rp -> B_aero)
    nozzle_x_cdm = -float(rocket.nozzle_to_cdm)
    nozzle_radius = float(getattr(motor, "nozzle_radius", 0.0) or 0.0)
    nozzle_area = float(getattr(motor, "nozzle_area", 0.0) or (math.pi * nozzle_radius * nozzle_radius))
    p_ref = getattr(motor, "reference_pressure", None)
    use_pressure_thrust = 1.0 if p_ref is not None else 0.0
    nozzle_p_ref = float(p_ref) if p_ref is not None else 0.0

    thrust_ecc_y = float(getattr(rocket, "thrust_eccentricity_x", 0.0) or 0.0)
    thrust_ecc_z = float(getattr(rocket, "thrust_eccentricity_y", 0.0) or 0.0)
    cp_ecc_y = float(getattr(rocket, "cp_eccentricity_x", 0.0) or 0.0)
    cp_ecc_z = float(getattr(rocket, "cp_eccentricity_y", 0.0) or 0.0)

    # 3. Axial drag & Barrowman aerodynamic surfaces (32 Mach knots)
    mach_grid = np.linspace(0.0, float(mach_max), N_MACH)
    aero_inv_dmach = float(N_MACH - 1) / float(mach_max)
    cd_on_tab = _repair_nonfinite_or_spike(
        np.array([_eval_func_clamped(rocket.power_on_drag, m) for m in mach_grid], dtype=np.float64),
        limit=100.0,
    )
    cd_off_tab = _repair_nonfinite_or_spike(
        np.array([_eval_func_clamped(rocket.power_off_drag, m) for m in mach_grid], dtype=np.float64),
        limit=100.0,
    )

    params: dict[str, float | np.ndarray] = {
        "use_spherical_earth": 1.0 if use_spherical_earth else 0.0,
        "gravity_j2_scale": float(gravity_j2_scale),
        "use_custom_env": 1.0,
        "env_alt_min": env_alt_min,
        "env_alt_max": env_alt_max,
        "env_inv_dalt": env_inv_dalt,
        "env_T_tab": env_T_tab,
        "env_P_tab": env_P_tab,
        "env_rho_tab": env_rho_tab,
        "env_a_tab": env_a_tab,
        "env_wn_tab": env_wn_tab,
        "env_we_tab": env_we_tab,
        "mot_t_min": burn_start_s,
        "mot_inv_dt": mot_inv_dt,
        "mot_inv_dt128": mot_inv_dt128,
        "mot_thrust_tab": mot_thrust_tab,
        "mot_mass_tab": mot_mass_tab,
        "mot_mdot_tab": mot_mdot_tab,
        "mot_xcm_tab": mot_xcm_tab,
        "mot_Ixx_cm_tab": mot_Ixx_cm_tab,
        "mot_Iyy_cm_tab": mot_Iyy_cm_tab,
        "mot_Izz_cm_tab": mot_Izz_cm_tab,
        "mot_Ixy_cm_tab": mot_Ixy_cm_tab,
        "mot_Ixz_cm_tab": mot_Ixz_cm_tab,
        "mot_Iyz_cm_tab": mot_Iyz_cm_tab,
        "mot_Idot_xx_tab": mot_Idot_xx_tab,
        "mot_Idot_yy_tab": mot_Idot_yy_tab,
        "mot_Idot_zz_tab": mot_Idot_zz_tab,
        "nozzle_x_cdm": nozzle_x_cdm,
        "nozzle_radius": nozzle_radius,
        "nozzle_area": nozzle_area,
        "nozzle_p_ref": nozzle_p_ref,
        "use_pressure_thrust": use_pressure_thrust,
        "thrust_ecc_y": thrust_ecc_y,
        "thrust_ecc_z": thrust_ecc_z,
        "cp_ecc_y": cp_ecc_y,
        "cp_ecc_z": cp_ecc_z,
        "S_ref": float(rocket.area),
        "aero_mach_min": 0.0,
        "aero_inv_dmach": aero_inv_dmach,
        "cd_on_tab": cd_on_tab,
        "cd_off_tab": cd_off_tab,
    }

    air_brakes_list = tuple(getattr(rocket, "air_brakes", ()))
    air_brake_ids = {id(ab) for ab in air_brakes_list}

    native_surfaces = [
        surf for surf, _ in rocket.aerodynamic_surfaces if id(surf) not in air_brake_ids
    ]
    if len(native_surfaces) > MAX_SURFACES:
        raise ValueError(
            f"RocketPyPlant6DOF supports up to {MAX_SURFACES} native surfaces, got {len(native_surfaces)}"
        )

    surf_S = np.zeros(MAX_SURFACES, dtype=np.float64)
    surf_L = np.full(MAX_SURFACES, 0.1, dtype=np.float64)
    surface_names: list[str] = []
    eps_alpha = 0.01  # rad for extracting local linear dCL/dalpha

    for idx in range(MAX_SURFACES):
        k = idx + 1
        if idx >= len(native_surfaces):
            params[f"s{k}_cla"] = np.zeros(N_MACH, dtype=np.float64)
            params[f"s{k}_xcp"] = np.zeros(N_MACH, dtype=np.float64)
            params[f"s{k}_clf"] = np.zeros(N_MACH, dtype=np.float64)
            params[f"s{k}_cld"] = np.zeros(N_MACH, dtype=np.float64)
            continue

        surf = native_surfaces[idx]
        surface_names.append(getattr(surf, "name", type(surf).__name__))
        surf_S[idx] = float(surf.reference_area)
        surf_L[idx] = float(surf.reference_length)
        # Verified: surfaces_cp_to_cdm[surf][2] points along +x_b nose for both csys=1 and csys=-1
        cp_x = float(rocket.surfaces_cp_to_cdm[surf][2])

        cla = np.zeros(N_MACH, dtype=np.float64)
        clf = np.zeros(N_MACH, dtype=np.float64)
        cld = np.zeros(N_MACH, dtype=np.float64)
        roll_params = getattr(surf, "roll_parameters", None)
        has_cl = hasattr(surf, "cl") and surf.cl is not None

        for j, m in enumerate(mach_grid):
            # Guard Prandtl-Glauert transonic singularity near Mach = 1.0
            m_eval = (0.97 if m < 1.0 else 1.03) if abs(m - 1.0) < 0.025 else float(m)
            if has_cl:
                c0 = _eval_func_2d(surf.cl, 0.0, m_eval)
                c1 = _eval_func_2d(surf.cl, eps_alpha, m_eval)
                cla[j] = (c1 - c0) / eps_alpha
            if roll_params is not None:
                clf_delta, cld_omega, cant_angle_rad = roll_params
                clf[j] = _eval_func_clamped(clf_delta, m_eval) * float(cant_angle_rad)
                cld[j] = _eval_func_clamped(cld_omega, m_eval)

        params[f"s{k}_cla"] = _repair_nonfinite_or_spike(cla, limit=500.0)
        params[f"s{k}_xcp"] = np.full(N_MACH, cp_x, dtype=np.float64)
        params[f"s{k}_clf"] = _repair_nonfinite_or_spike(clf, limit=500.0)
        params[f"s{k}_cld"] = _repair_nonfinite_or_spike(cld, limit=1.0e5)

    params["surf_S"] = surf_S
    params["surf_L"] = surf_L

    # Always initialize the 7 input slots to 0.0 (Rumoca c-ode defaults input Real to NaN)
    for inp_name in (
        "motor_on",
        "F_aero_ext_bx",
        "F_aero_ext_by",
        "F_aero_ext_bz",
        "M_aero_ext_bx",
        "M_aero_ext_by",
        "M_aero_ext_bz",
    ):
        params[inp_name] = 0.0

    effective_1rl_m = _compute_effective_1rl(rocket, rail_length)
    rail_button_phi_rad = _compute_rail_button_phi_rad(rocket)

    return RocketPyExtractedParams(
        params=params,
        effective_1rl_m=effective_1rl_m,
        rail_button_phi_rad=rail_button_phi_rad,
        burn_start_s=burn_start_s,
        burn_end_s=burn_end_s,
        lat_deg=float(environment.latitude),
        lon_deg=float(environment.longitude),
        elevation_m=elev_m,
        rocket_area_m2=float(rocket.area),
        csys=int(rocket._csys),
        air_brakes=air_brakes_list,
        surface_names=tuple(surface_names),
    )
