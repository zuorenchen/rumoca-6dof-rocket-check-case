"""NESC 2015 check-case residual computation and reference CSV loaders."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np

from sim.py.ic_builder import E2, FT2M, RE_WGS84

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
REF_DATA = REPO_ROOT / "reference" / "data"
RESULTS_DIR = REPO_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

PASSIVE_CASE_IDS = [
    "Atmos_01", "Atmos_02", "Atmos_03", "Atmos_04", "Atmos_05",
    "Atmos_06", "Atmos_07", "Atmos_08", "Atmos_09", "Atmos_10",
]
ATMOS_CASE_IDS = [*PASSIVE_CASE_IDS, "Atmos_17"]

ORBITAL_CASE_IDS = [
    "Orbit_02", "Orbit_03A", "Orbit_03B", "Orbit_04",
    "Orbit_05A", "Orbit_05B", "Orbit_05C",
    "Orbit_06A", "Orbit_06B", "Orbit_06C", "Orbit_06D",
    "Orbit_07A", "Orbit_07B", "Orbit_07C", "Orbit_07D",
    "Orbit_08A", "Orbit_08B",
    "Orbit_09A", "Orbit_09B", "Orbit_09C", "Orbit_09D",
    "Orbit_10A", "Orbit_10B", "Orbit_10C", "Orbit_10D",
    "Orbit_11",
]

PASSIVE_DESCRIPTIONS: dict[str, str] = {
    "Atmos_01": "Dropped sphere, dragless",
    "Atmos_02": "Tumbling brick, no damping",
    "Atmos_03": "Tumbling brick, damped",
    "Atmos_04": "Sphere drop, round, non-rot, 1/r²",
    "Atmos_05": "Sphere drop, round, rot, 1/r²",
    "Atmos_06": "Dropped sphere, CD=0.1, WGS-84",
    "Atmos_07": "Steady wind (+20 ft/s E)",
    "Atmos_08": "2D wind shear (-20 ft/s + 0.003 h)",
    "Atmos_09": "Eastward cannonball",
    "Atmos_10": "Northward cannonball / Coriolis",
}

ORBITAL_DESCRIPTIONS: dict[str, str] = {
    "Orbit_02": "2-body propagation, ISS",
    "Orbit_03A": "4×4 GEM-T1 gravity, ISS",
    "Orbit_03B": "8×8 GEM-T1 gravity, ISS",
    "Orbit_04": "Sun/Moon 3rd-body, ISS",
    "Orbit_05A": "MET, min solar (F10.7=70, Ap=0)",
    "Orbit_05B": "MET, mean solar (F10.7=128.8, Ap=15.7)",
    "Orbit_05C": "MET, max solar (F10.7=250, Ap=25)",
    "Orbit_06A": "Sphere drag, fixed ρ=1.4e-12",
    "Orbit_06B": "Sphere drag, dynamic MET",
    "Orbit_06C": "Plane-change pulse (-29 kN Y)",
    "Orbit_06D": "Escape pulse to 105,600 km (+66.4 kN X)",
    "Orbit_07A": "Ellip, 4×4 + 3rd-body",
    "Orbit_07B": "Ellip, 8×8 + 3rd-body",
    "Orbit_07C": "Ellip, 4×4 + 3rd-body + MET drag",
    "Orbit_07D": "Ellip, 8×8 + 3rd-body + MET drag",
    "Orbit_08A": "ISS torque-free, zero inertial rate",
    "Orbit_08B": "ISS torque-free, zero LVLH rate",
    "Orbit_09A": "ISS +10 N·m X torque, zero inertial",
    "Orbit_09B": "ISS +10 N·m X torque, zero LVLH",
    "Orbit_09C": "ISS +10 N, +10 N·m X, zero inertial",
    "Orbit_09D": "ISS +10 N, +10 N·m X, zero LVLH",
    "Orbit_10A": "GG cylinder, circ, zero LVLH rate",
    "Orbit_10B": "GG cylinder, circ, +0.01°/s pitch",
    "Orbit_10C": "GG cylinder, ellip, zero LVLH rate",
    "Orbit_10D": "GG cylinder, ellip, +0.01°/s pitch",
    "Orbit_11": "Full ISS: 8×8 + 3B + MET drag + GG",
}


def load_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", newline="") as fp:
        reader = csv.DictReader(fp)
        cols: dict[str, list[float]] = {k: [] for k in (reader.fieldnames or [])}
        for row in reader:
            for k, v in row.items():
                if k is None:
                    continue
                cols[k].append(float(v) if v not in ("", None) else math.nan)
    return {k: np.asarray(v, dtype=np.float64) for k, v in cols.items()}


def interp_series(t_ref: np.ndarray, t_src: np.ndarray, y_src: np.ndarray) -> np.ndarray:
    return np.interp(t_ref, t_src, y_src)


def _ecef_ft_from_lla(lat_deg: np.ndarray, lon_deg: np.ndarray, alt_ft: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    h = alt_ft * FT2M
    sp, cp = np.sin(lat), np.cos(lat)
    sl, cl = np.sin(lon), np.cos(lon)
    n = RE_WGS84 / np.sqrt(1.0 - E2 * sp * sp)
    return (n + h) * cp * cl / FT2M, (n + h) * cp * sl / FT2M, (n * (1.0 - E2) + h) * sp / FT2M


def pos_err_ft(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return (t_common, 3D position difference [ft]) evaluated on a's timestamps."""
    ta, tb = a["time"], b["time"]
    t_max = min(ta[-1], tb[-1])
    mask = ta <= t_max + 1e-9
    t = ta[mask]
    if "eiPosition_ft_X" in a and "eiPosition_ft_X" in b:
        dx = a["eiPosition_ft_X"][mask] - interp_series(t, tb, b["eiPosition_ft_X"])
        dy = a["eiPosition_ft_Y"][mask] - interp_series(t, tb, b["eiPosition_ft_Y"])
        dz = a["eiPosition_ft_Z"][mask] - interp_series(t, tb, b["eiPosition_ft_Z"])
    elif "gePosition_ft_X" in a and "gePosition_ft_X" in b:
        dx = a["gePosition_ft_X"][mask] - interp_series(t, tb, b["gePosition_ft_X"])
        dy = a["gePosition_ft_Y"][mask] - interp_series(t, tb, b["gePosition_ft_Y"])
        dz = a["gePosition_ft_Z"][mask] - interp_series(t, tb, b["gePosition_ft_Z"])
    else:
        ax, ay, az = _ecef_ft_from_lla(a["latitude_deg"][mask], a["longitude_deg"][mask], a["altitudeMsl_ft"][mask])
        bx, by, bz = _ecef_ft_from_lla(
            interp_series(t, tb, b["latitude_deg"]),
            interp_series(t, tb, b["longitude_deg"]),
            interp_series(t, tb, b["altitudeMsl_ft"]),
        )
        dx, dy, dz = ax - bx, ay - by, az - bz
    return t, np.sqrt(dx * dx + dy * dy + dz * dz)


def vel_err_fps(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (t_common, 3D ECI velocity difference [ft/s]) evaluated on a's timestamps."""
    vcols = ("eiVelocity_ft_s_X", "eiVelocity_ft_s_Y", "eiVelocity_ft_s_Z")
    ta, tb = a["time"], b["time"]
    t_max = min(ta[-1], tb[-1])
    mask = ta <= t_max + 1e-9
    t = ta[mask]
    if not all(c in a and c in b for c in vcols):
        return t, None
    dvx = a[vcols[0]][mask] - interp_series(t, tb, b[vcols[0]])
    dvy = a[vcols[1]][mask] - interp_series(t, tb, b[vcols[1]])
    dvz = a[vcols[2]][mask] - interp_series(t, tb, b[vcols[2]])
    return t, np.sqrt(dvx * dvx + dvy * dvy + dvz * dvz)


def angle_diff_deg(a_deg: np.ndarray, b_deg: np.ndarray) -> np.ndarray:
    """Trigonometric wrapped angle difference (NASA Vol. II Eq. 37) in degrees."""
    a = np.radians(a_deg)
    b = np.radians(b_deg)
    return np.degrees(np.arctan2(np.sin(a) * np.cos(b) - np.cos(a) * np.sin(b),
                                 np.cos(a) * np.cos(b) + np.sin(a) * np.sin(b)))


def compare_passive_case(case_id: str) -> dict[str, Any]:
    our_csv = RESULTS_DIR / f"{case_id.lower()}_rumoca.csv"
    ours = load_csv(our_csv)
    case_dir = REF_DATA / case_id
    sim_csvs = sorted(case_dir.rglob("*.csv"))
    eul_cols = ("eulerAngle_deg_Roll", "eulerAngle_deg_Pitch", "eulerAngle_deg_Yaw")
    rate_cols = (
        "bodyAngularRateWrtEi_deg_s_Roll",
        "bodyAngularRateWrtEi_deg_s_Pitch",
        "bodyAngularRateWrtEi_deg_s_Yaw",
    )
    metrics = []
    for sp in sim_csvs:
        ref = load_csv(sp)
        t, dr = pos_err_ft(ref, ours)
        _, dv = vel_err_fps(ref, ours)
        final_vel = float(dv[-1]) if dv is not None else math.nan
        max_vel = float(np.nanmax(dv)) if dv is not None else math.nan
        alt_err = np.abs(ref["altitudeMsl_ft"][: t.size] - interp_series(t, ours["time"], ours["altitudeMsl_ft"]))
        max_eul = math.nan
        if all(c in ref and c in ours for c in eul_cols):
            e_errs = [
                np.nanmax(np.abs(angle_diff_deg(ref[c][: t.size], interp_series(t, ours["time"], ours[c]))))
                for c in eul_cols
            ]
            max_eul = float(max(e_errs))
        max_rate = math.nan
        if all(c in ref and c in ours for c in rate_cols):
            r_errs = [
                np.nanmax(np.abs(ref[c][: t.size] - interp_series(t, ours["time"], ours[c])))
                for c in rate_cols
            ]
            max_rate = float(max(r_errs))
        metrics.append({
            "sim": sp.stem,
            "final_pos_err_ft": float(dr[-1]),
            "max_pos_err_ft": float(np.nanmax(dr)),
            "final_vel_err_fps": final_vel,
            "max_vel_err_fps": max_vel,
            "max_alt_err_ft": float(np.nanmax(alt_err)),
            "max_euler_err_deg": max_eul,
            "max_rate_err_deg_s": max_rate,
            "ref": ref,
        })
    return {"case": case_id, "ours": ours, "sims": metrics}


def compare_case17() -> dict[str, Any]:
    ours_py = load_csv(RESULTS_DIR / "case17_rumoca.csv")
    ours_c = load_csv(RESULTS_DIR / "case17_c.csv")
    c17_dir = REF_DATA / "Atmos_17" / "Atmos_17_TwoStageRocketToOrbit"
    sim04 = load_csv(c17_dir / "Atmos_17_sim_04.csv")
    sim05 = load_csv(c17_dir / "Atmos_17_sim_05.csv")
    sim06 = load_csv(c17_dir / "Atmos_17_sim_06.csv")

    t, dr_py_04 = pos_err_ft(sim04, ours_py)
    _, dr_c_04 = pos_err_ft(sim04, ours_c)
    _, dr_05_04 = pos_err_ft(sim04, sim05)
    _, dr_py_c = pos_err_ft(ours_py, ours_c)
    _, dv_py_04 = vel_err_fps(sim04, ours_py)
    _, dv_c_04 = vel_err_fps(sim04, ours_c)
    _, dv_05_04 = vel_err_fps(sim04, sim05)

    def max_diff(col: str, ref: dict[str, np.ndarray], src: dict[str, np.ndarray]) -> tuple[float, float]:
        d = ref[col] - interp_series(ref["time"], src["time"], src[col])
        return float(np.nanmax(np.abs(d))), float(d[-1])

    col_report = {}
    for col in [
        "altitudeMsl_ft", "longitude_deg", "latitude_deg",
        "eulerAngle_deg_Pitch", "eulerAngle_deg_Yaw", "eulerAngle_deg_Roll",
        "bodyAngularRateWrtEi_deg_s_Pitch", "localGravity_ft_s2",
        "ambientTemperature_dgR", "airDensity_slug_ft3", "speedOfSound_ft_s",
        "aero_bodyForce_lbf_X", "aero_bodyForce_lbf_Z", "aero_bodyMoment_ftlbf_M",
        "dynamicPressure_lbf_ft2", "mach",
    ]:
        col_report[col] = {
            "py_vs_04": max_diff(col, sim04, ours_py),
            "c_vs_04": max_diff(col, sim04, ours_c),
            "05_vs_04": max_diff(col, sim04, sim05),
        }

    if dv_py_04 is not None and dv_c_04 is not None and dv_05_04 is not None:
        col_report["eiVelocity_3d_ft_s"] = {
            "py_vs_04": (float(np.nanmax(dv_py_04)), float(dv_py_04[-1])),
            "c_vs_04": (float(np.nanmax(dv_c_04)), float(dv_c_04[-1])),
            "05_vs_04": (float(np.nanmax(dv_05_04)), float(dv_05_04[-1])),
        }

    # Phase-wise peak 3D position error [ft]
    phases = {}
    for pname, t0, t1 in [
        ("S1_burn [0, 37.38s]", 0.0, 37.38),
        ("Coast [37.38, 134.17s]", 37.38, 134.17),
        ("S2_burn [134.17, 195.36s]", 134.17, 195.36),
        ("Orbit [195.36, 200s]", 195.36, 200.0),
    ]:
        m = (t >= t0) & (t <= t1)
        phases[pname] = {
            "py_max_ft": float(np.max(dr_py_04[m])),
            "c_max_ft": float(np.max(dr_c_04[m])),
            "05_max_ft": float(np.max(dr_05_04[m])),
        }

    return {
        "ours_py": ours_py,
        "ours_c": ours_c,
        "sim04": sim04,
        "sim05": sim05,
        "sim06": sim06,
        "t": t,
        "dr_py_04": dr_py_04,
        "dr_c_04": dr_c_04,
        "dr_05_04": dr_05_04,
        "dr_py_c": dr_py_c,
        "dv_py_04": dv_py_04,
        "dv_c_04": dv_c_04,
        "dv_05_04": dv_05_04,
        "col_report": col_report,
        "phases": phases,
    }


def _is_corrupted_orbital_ref(ref: dict[str, np.ndarray]) -> bool:
    if "eiPosition_m_X" not in ref or ref["time"].size == 0:
        return True
    rmag = np.sqrt(ref["eiPosition_m_X"] ** 2 + ref["eiPosition_m_Y"] ** 2 + ref["eiPosition_m_Z"] ** 2)
    if float(np.nanmax(rmag)) < 1.0e6:
        return True
    if "airDensity_kg_m3" in ref:
        rho = ref["airDensity_kg_m3"]
        if np.any(np.isfinite(rho)) and float(np.nanmin(rho)) < -1.0e-20:
            return True
    return False


def compare_orbital_case(case_id: str) -> dict[str, Any]:
    our_csv = RESULTS_DIR / f"{case_id.lower()}_rumoca.csv"
    ours = load_csv(our_csv)
    case_dir = REF_DATA / case_id
    sim_csvs = sorted(case_dir.rglob("*.csv"))
    eul_cols = ("eulerAngle_rad_Roll", "eulerAngle_rad_Pitch", "eulerAngle_rad_Yaw")
    rate_cols = (
        "bodyAngularRateWrtEi_rad_s_Roll",
        "bodyAngularRateWrtEi_rad_s_Pitch",
        "bodyAngularRateWrtEi_rad_s_Yaw",
    )
    metrics = []
    skipped = []
    for sp in sim_csvs:
        ref = load_csv(sp)
        if _is_corrupted_orbital_ref(ref):
            skipped.append(sp.stem)
            continue
        tr = ref["time"]
        t_max = min(tr[-1], ours["time"][-1])
        mask = tr <= t_max + 1e-6
        t = tr[mask]
        dx = ref["eiPosition_m_X"][mask] - interp_series(t, ours["time"], ours["eiPosition_m_X"])
        dy = ref["eiPosition_m_Y"][mask] - interp_series(t, ours["time"], ours["eiPosition_m_Y"])
        dz = ref["eiPosition_m_Z"][mask] - interp_series(t, ours["time"], ours["eiPosition_m_Z"])
        dr_eci = np.sqrt(dx * dx + dy * dy + dz * dz)

        max_ecef = math.nan
        if "gePosition_m_X" in ref:
            ex = ref["gePosition_m_X"][mask] - interp_series(t, ours["time"], ours["gePosition_m_X"])
            ey = ref["gePosition_m_Y"][mask] - interp_series(t, ours["time"], ours["gePosition_m_Y"])
            ez = ref["gePosition_m_Z"][mask] - interp_series(t, ours["time"], ours["gePosition_m_Z"])
            max_ecef = float(np.nanmax(np.sqrt(ex * ex + ey * ey + ez * ez)))

        max_eul_deg = math.nan
        if all(c in ref for c in eul_cols):
            e_errs = [
                np.nanmax(np.abs(angle_diff_deg(np.degrees(ref[c][mask]), np.degrees(interp_series(t, ours["time"], ours[c])))))
                for c in eul_cols
            ]
            max_eul_deg = float(max(e_errs))

        max_rate_deg_s = math.nan
        if all(c in ref for c in rate_cols):
            r_errs = [
                np.nanmax(np.abs(np.degrees(ref[c][mask] - interp_series(t, ours["time"], ours[c]))))
                for c in rate_cols
            ]
            max_rate_deg_s = float(max(r_errs))

        med_rho_rel = math.nan
        max_rho_rel = math.nan
        if "airDensity_kg_m3" in ref:
            r_ref = ref["airDensity_kg_m3"][mask]
            r_our = interp_series(t, ours["time"], ours["airDensity_kg_m3"])
            valid = np.isfinite(r_ref) & (r_ref > 1.0e-18) & (r_our > 0.0)
            if np.any(valid) and float(np.nanstd(r_our[valid])) > 0.0:
                rel = np.abs(r_our[valid] - r_ref[valid]) / r_ref[valid]
                med_rho_rel = float(np.median(rel))
                max_rho_rel = float(np.max(rel))

        med_temp_err_k = math.nan
        if "ambientTemperature_dgK" in ref:
            t_ref = ref["ambientTemperature_dgK"][mask]
            t_our = interp_series(t, ours["time"], ours["ambientTemperature_dgK"])
            valid = np.isfinite(t_ref) & (t_ref > 0.0)
            if np.any(valid):
                med_temp_err_k = float(np.median(np.abs(t_our[valid] - t_ref[valid])))

        final_vel_mps = math.nan
        max_vel_mps = math.nan
        vcols = ("eiVelocity_m_s_X", "eiVelocity_m_s_Y", "eiVelocity_m_s_Z")
        if all(c in ref and c in ours for c in vcols):
            vx = ref[vcols[0]][mask] - interp_series(t, ours["time"], ours[vcols[0]])
            vy = ref[vcols[1]][mask] - interp_series(t, ours["time"], ours[vcols[1]])
            vz = ref[vcols[2]][mask] - interp_series(t, ours["time"], ours[vcols[2]])
            dv = np.sqrt(vx * vx + vy * vy + vz * vz)
            final_vel_mps = float(dv[-1])
            max_vel_mps = float(np.nanmax(dv))

        metrics.append({
            "sim": sp.stem,
            "final_eci_err_m": float(dr_eci[-1]),
            "max_eci_err_m": float(np.nanmax(dr_eci)),
            "final_vel_err_mps": final_vel_mps,
            "max_vel_err_mps": max_vel_mps,
            "max_ecef_err_m": max_ecef,
            "max_eul_err_deg": max_eul_deg,
            "max_rate_err_deg_s": max_rate_deg_s,
            "med_rho_rel": med_rho_rel,
            "max_rho_rel": max_rho_rel,
            "med_temp_err_k": med_temp_err_k,
            "ref": ref,
        })
    return {"case": case_id, "ours": ours, "sims": metrics, "skipped": skipped}
