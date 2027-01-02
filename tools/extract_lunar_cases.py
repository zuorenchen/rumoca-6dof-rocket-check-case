#!/usr/bin/env python3
"""Generate all 17 declarative lunar TOML configs directly from NASA NESC 2023 CSVs & specs."""

from __future__ import annotations

import csv
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "reference" / "lunar" / "data"
OUT_DIR = REPO_ROOT / "params" / "cases" / "lunar"

# Verified against NESC-RP-23-01853 Vol. 1 Table B, Table C, Table D, and Sec. 7.7
CYLINDER = dict(
    body="cylinder",
    mass_kg=1000.0,
    Ixx=500.0,
    Iyy=12250.0,
    Izz=12250.0,
    Ixy=0.0,
    Iyz=0.0,
    Izx=0.0,
)
APOLLO = dict(
    body="apollo_lm",
    mass_kg=16642.0,
    Ixx=36502.7,
    Iyy=38372.4,
    Izz=36514.9,
    Ixy=-27.1,
    Iyz=1152.4,
    Izx=233.2,
)

# (case_id, scn_dir, file_prefix, body_dict, grav_mode, third_body, duration_s, sensor_b, has_moment_profile)
SCENARIOS = [
    ("Lunar_01",  "scn_1",  "Lunar_01",  CYLINDER, "point_mass", False,  28800.0, [0.0, 0.0, 0.0],   False),
    ("Lunar_02",  "scn_2",  "Lunar_02",  CYLINDER, "grail_8",    False,  28800.0, [0.0, 0.0, 0.0],   False),
    ("Lunar_03",  "scn_3",  "Lunar_03",  CYLINDER, "grail_320",  False,  28800.0, [0.0, 0.0, 0.0],   False),
    ("Lunar_04",  "scn_4",  "Lunar_04",  APOLLO,   "grail_8",    False,  28800.0, [0.0, 0.0, 0.0],   False),
    ("Lunar_05",  "scn_5",  "Lunar_05",  APOLLO,   "grail_8",    True,   28800.0, [0.0, 0.0, 0.0],   False),
    ("Lunar_05a", "scn_5a", "Lunar_05a", APOLLO,   "grail_8",    True,   28800.0, [0.0, 0.0, 0.0],   False),
    ("Lunar_06",  "scn_6",  "Lunar_06",  CYLINDER, "grail_8",    True,  100800.0, [0.0, 0.0, 0.0],   False),
    ("Lunar_06a", "scn_6a", "Lunar_06a", CYLINDER, "grail_8",    True,  100800.0, [0.0, 0.0, 0.0],   False),
    ("Lunar_07",  "scn_7",  "Lunar_07",  APOLLO,   "grail_8",    True,  100800.0, [0.0, 0.0, 0.0],   False),
    ("Lunar_08",  "scn_8",  "Lunar_08",  APOLLO,   "grail_8",    True,  604800.0, [0.0, 0.0, 0.0],   False),
    ("Lunar_08a", "scn_8a", "Lunar_08a", APOLLO,   "grail_8",    True,  604800.0, [0.0, 0.0, 0.0],   False),
    ("Lunar_08b", "scn_8b", "Lunar_08b", APOLLO,   "grail_8",    True,  604800.0, [0.0, 0.0, 0.0],   False),
    ("Lunar_08c", "scn_8c", "Lunar_08c", APOLLO,   "grail_8",    True,  604800.0, [0.0, 0.0, 0.0],   False),
    ("Lunar_08d", "scn_8d", "Lunar_08d", APOLLO,   "grail_8",    True,  604800.0, [0.0, 0.0, 0.0],   False),
    ("Lunar_09",  "scn_9",  "Lunar_09",  APOLLO,   "grail_8",    True,   28800.0, [1.0, 0.0, 0.0],   False),
    ("Lunar_09a", "scn_9a", "Lunar_09a", APOLLO,   "grail_8",    True,   28800.0, [0.5, 1.0, -2.0],  False),
    ("Lunar_09b", "scn_9b", "Lunar_09b", APOLLO,   "grail_8",    True,   28800.0, [0.5, 1.0, -2.0],  True),
]

import sys
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from rocket_params import MU_MOON_DE440, MU_MOON_GRAIL


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for case_id, scn, prefix, body, grav, tb, dur, sensor, mp in SCENARIOS:
        # Use sim_07 as primary IC source (verified 4.45e-16 match with gggrx_1200a & DE440)
        csv_path = DATA_ROOT / scn / f"{prefix}_sim_07.csv"
        with csv_path.open("r", encoding="utf-8") as fh:
            r0 = next(csv.DictReader(fh))
        j2000_utc_s = float(r0["j2000UtcTime_s"])
        r_start = [float(r0[f"miPosition_m_{c}"]) for c in "XYZ"]
        v_start = [float(r0[f"miVelocity_m_s_{c}"]) for c in "XYZ"]
        q_start = [float(r0[f"quaternionWrtMi_{c}"]) for c in ("W", "X", "Y", "Z")]
        # Normalize quaternion
        qnorm = sum(x * x for x in q_start) ** 0.5
        q_start = [x / qnorm for x in q_start]
        omega_start = [float(r0[f"bodyAngularRateWrtMi_deg_s_{c}"]) * 0.017453292519943295 for c in ("Roll", "Pitch", "Yaw")]

        mu_c = MU_MOON_DE440 if grav == "point_mass" else MU_MOON_GRAIL
        grav_order = 0 if grav == "point_mass" else (8 if grav == "grail_8" else 320)
        fname = f"{case_id.lower()}.toml"

        text = f"""# Declarative check-case configuration for unified RocketModel.Plant.RigidBody6DOF

[meta]
case_id = "{case_id}"
category = "lunar"
description = "NESC 2023 lunar {grav}{' + 3B' if tb else ''} ({body['body']})"
plant = "unified_lunar"
output_format = "lunar"
body = "{body['body']}"
scn_dir = "{scn}"
file_prefix = "{prefix}"
grav_model = "{grav}"
reference = "NESC-RP-23-01853 Vol. 1 ({case_id})"

[simulation]
t_end_s = {dur:.1f}
dt_out_s = 60.0
rtol = 1e-12
atol = 1e-12
j2000_utc0_s = {j2000_utc_s:.15g}
tai_minus_utc_s = 37.0
dut1_s = 0.0
has_moment_profile = {"true" if mp else "false"}

[initial_conditions]
mode = "inertial"
r_eci_m = [{', '.join(f'{x:.17g}' for x in r_start)}]
v_eci_mps = [{', '.join(f'{x:.17g}' for x in v_start)}]
q_ib = [{', '.join(f'{x:.17g}' for x in q_start)}]
omega_b_rad_s = [{', '.join(f'{x:.17g}' for x in omega_start)}]

[model]
env_mode = 2.0
aero_mode = 0.0
prop_mode = 0.0
qnorm_gain = 0.0
lunar_grav_order = {float(grav_order):.1f}
lunar_use_third_body = {1.0 if tb else 0.0}
mu_central = {mu_c:.16e}
use_grav_gradient = 0.0
mass_kg = {body['mass_kg']}
Ixx = {body['Ixx']}
Iyy = {body['Iyy']}
Izz = {body['Izz']}
Ixy = {body['Ixy']}
Iyz = {body['Iyz']}
Izx = {body['Izx']}
r_sensor_b = {sensor}
"""
        (OUT_DIR / fname).write_text(text, encoding="utf-8")
        print(f"wrote params/cases/lunar/{fname} (t0_j2000_utc={j2000_utc_s:.2f}s, grav={grav}, 3B={tb})")


if __name__ == "__main__":
    main()
