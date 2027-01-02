"""Single-source Python loader for physical, environment, and vehicle parameters (params/*.toml)."""

from __future__ import annotations

import copy
import tomllib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
PARAMS_DIR = REPO_ROOT / "params"


def load_toml_section(filename: str) -> dict[str, Any]:
    """Load a TOML parameter file from ``params/``."""
    return tomllib.loads((PARAMS_DIR / filename).read_text(encoding="utf-8"))


def load_params(overrides: dict[str, dict[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    """Load all TOML parameter bundles with optional deep-merged section overrides."""
    bundle = {
        "constants": load_toml_section("constants.toml"),
        "environment": load_toml_section("environment.toml"),
        "vehicle_nesc": load_toml_section("vehicle_nesc.toml"),
        "vehicle_two_stage_lv": load_toml_section("vehicle_two_stage_lv.toml"),
    }
    if overrides:
        bundle = copy.deepcopy(bundle)
        for name, updates in overrides.items():
            target = bundle[name]
            for sec, vals in updates.items():
                if isinstance(vals, dict) and isinstance(target.get(sec), dict):
                    target[sec].update(vals)
                else:
                    target[sec] = vals
    return bundle


CONSTANTS = load_toml_section("constants.toml")
ENVIRONMENT = load_toml_section("environment.toml")
VEHICLE_NESC = load_toml_section("vehicle_nesc.toml")
VEHICLE_TWO_STAGE_LV = load_toml_section("vehicle_two_stage_lv.toml")


def get_vehicle_params(name: str = "nesc") -> dict[str, Any]:
    """Return raw TOML dictionary for ``'nesc'`` or ``'two_stage_lv'``."""
    if name == "nesc":
        return VEHICLE_NESC
    if name == "two_stage_lv":
        return VEHICLE_TWO_STAGE_LV
    raise ValueError(f"Unknown vehicle {name!r}; expected 'nesc' or 'two_stage_lv'")

# Physical & geodetic constants
PI: float = float(CONSTANTS["math"]["pi"])
DEG2RAD: float = PI / 180.0
RAD2DEG: float = 180.0 / PI

RE_WGS84: float = float(CONSTANTS["wgs84"]["re_m"])
INV_F: float = float(CONSTANTS["wgs84"]["inv_f"])
F_WGS84: float = 1.0 / INV_F
RP_WGS84: float = RE_WGS84 * (1.0 - F_WGS84)
E2: float = F_WGS84 * (2.0 - F_WGS84)
EP2: float = (RE_WGS84 * RE_WGS84 - RP_WGS84 * RP_WGS84) / (RP_WGS84 * RP_WGS84)
R_SPHERE: float = float(CONSTANTS["wgs84"]["r_sphere_m"])
OMEGA_E: float = float(CONSTANTS["wgs84"]["omega_e_rad_s"])

MU_WGS84: float = float(CONSTANTS["gravity"]["mu_m3_s2"])
J2_WGS84: float = float(CONSTANTS["gravity"]["j2"])
G0_STD: float = float(CONSTANTS["standard_gravity"]["g0_prop_m_s2"])
R0_US76: float = float(ENVIRONMENT["us76"]["r0_m"])

# Exact SI <-> US customary conversion factors
FT2M: float = float(CONSTANTS["units"]["ft2m"])
LBF2N: float = float(CONSTANTS["units"]["lbf2n"])
SLUG2KG: float = LBF2N / FT2M

# NESC 2023 Lunar constants (single source from params/constants.toml)
MU_MOON_DE440: float = float(CONSTANTS["lunar"]["mu_moon_de440_m3_s2"])
MU_MOON_GRAIL: float = float(CONSTANTS["lunar"]["mu_moon_grail_m3_s2"])
MU_EARTH_DE440: float = float(CONSTANTS["lunar"]["mu_earth_de440_m3_s2"])
MU_SUN_DE440: float = float(CONSTANTS["lunar"]["mu_sun_de440_m3_s2"])
R_MOON_IAU_M: float = float(CONSTANTS["lunar"]["r_moon_iau_m"])
R_MOON_GRAIL_M: float = float(CONSTANTS["lunar"]["r_moon_grail_m"])
LUNAR_TAI_MINUS_UTC_S: float = float(CONSTANTS["lunar"]["tai_minus_utc_s"])

# NESC two-stage rocket constants
_veh = VEHICLE_NESC["vehicle"]
_s1 = VEHICLE_NESC["stage1"]
_s2 = VEHICLE_NESC["stage2"]

VEHICLE_RADIUS_M: float = float(_veh["radius_m"])
COAST_DURATION_S: float = float(_veh["coast_duration_s"])
K_JET: float = float(_veh["k_jet"])

S1_M_FULL: float = float(_s1["m_full_kg"])
S1_M_EMPTY: float = float(_s1["m_empty_kg"])
S1_IXX_FULL: float = float(_s1["ixx_full_kgm2"])
S1_IXX_EMPTY: float = float(_s1["ixx_empty_kgm2"])
S1_IYY_FULL: float = float(_s1["iyy_full_kgm2"])
S1_IYY_EMPTY: float = float(_s1["iyy_empty_kgm2"])
S1_XCG_FULL: float = float(_s1["xcg_full_m"])
S1_XCG_EMPTY: float = float(_s1["xcg_empty_m"])
S1_XMRC: float = float(_s1["xmrc_m"])
S1_THRUST_N: float = float(_s1["thrust_n"])
S1_ISP_S: float = float(_s1["isp_s"])
S1_MDOT_KG_S: float = S1_THRUST_N / (S1_ISP_S * G0_STD)
S1_BURN_S: float = (S1_M_FULL - S1_M_EMPTY) / S1_MDOT_KG_S
S1_XNOZ_VRS_M: float = float(_s1["x_noz_vrs_m"])

S2_M_FULL: float = float(_s2["m_full_kg"])
S2_M_EMPTY: float = float(_s2["m_empty_kg"])
S2_IXX_FULL: float = float(_s2["ixx_full_kgm2"])
S2_IXX_EMPTY: float = float(_s2["ixx_empty_kgm2"])
S2_IYY_FULL: float = float(_s2["iyy_full_kgm2"])
S2_IYY_EMPTY: float = float(_s2["iyy_empty_kgm2"])
S2_XCG_FULL: float = float(_s2["xcg_full_m"])
S2_XCG_EMPTY: float = float(_s2["xcg_empty_m"])
S2_XMRC: float = float(_s2["xmrc_m"])
S2_THRUST_N: float = float(_s2["thrust_n"])
S2_ISP_S: float = float(_s2["isp_s"])
S2_MDOT_KG_S: float = S2_THRUST_N / (S2_ISP_S * G0_STD)
S2_BURN_S: float = (S2_M_FULL - S2_M_EMPTY) / S2_MDOT_KG_S
S2_XNOZ_VRS_M: float = float(_s2["x_noz_vrs_m"])

DELTA_XCG_STAGE_M: float = S1_XCG_EMPTY - S2_XCG_FULL

# Default sensor mounting stations in VRS [m]
DEFAULT_IMU_POS_VRS_M: tuple[float, float, float] = tuple(float(x) for x in VEHICLE_NESC["imu"]["pos_vrs_m"])  # type: ignore[assignment]
DEFAULT_GPS_POS_VRS_M: tuple[float, float, float] = tuple(float(x) for x in VEHICLE_NESC["gps"]["pos_vrs_m"])  # type: ignore[assignment]
