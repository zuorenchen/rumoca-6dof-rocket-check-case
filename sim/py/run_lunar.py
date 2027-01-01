#!/usr/bin/env python3
"""Run all 17 NASA NESC 2023 Lunar check-cases on the lean `unified_lunar` hybrid plant."""

from __future__ import annotations

import ctypes
import csv
import json
import math
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.py.plant_wrapper import CPlant

LUNAR_TOML_DIR = REPO_ROOT / "params" / "cases" / "lunar"
EPHEM_JSON = REPO_ROOT / "params" / "lunar_ephem_de440.json"
GRAIL_BIN = REPO_ROOT / "params" / "grail_320.bin"
GRAIL_SO = REPO_ROOT / "build" / "libgrail.so"
REF_DATA_ROOT = REPO_ROOT / "reference" / "lunar" / "data"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "lunar"

# Exact 12-phase 60 s periodic open-loop moment profile for Lunar_09b (t_start = 30 s, period = 720 s)
# Verified against Lunar_09b_sim_07.csv to 0.00 N*m residual.
LUNAR_09B_PHASES = np.array(
    [
        [+5.0, 0.0, 0.0],
        [-5.0, 0.0, 0.0],
        [0.0, +4.0, 0.0],
        [0.0, -4.0, 0.0],
        [0.0, 0.0, +2.5],
        [0.0, 0.0, -2.5],
        [+5.0, +4.0, 0.0],
        [-5.0, -4.0, 0.0],
        [0.0, +4.0, +2.5],
        [0.0, -4.0, -2.5],
        [+5.0, +4.0, +2.5],
        [-5.0, -4.0, -2.5],
    ],
    dtype=np.float64,
)


def lunar_09b_moment(t: float) -> np.ndarray:
    """Return body-frame external moment [N*m] at elapsed time `t` for Case 9b."""
    if t < 30.0:
        return np.zeros(3, dtype=np.float64)
    idx = int(math.floor((t - 30.0) / 60.0)) % 12
    return LUNAR_09B_PHASES[idx]


class LunarEphemeris:
    """Offline cubic-spline DE440 ephemeris & MI->PAM quaternion evaluator (<1.5 cm, <5e-13 rad)."""

    def __init__(self, json_path: Path = EPHEM_JSON) -> None:
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        self._windows = []
        for name, d in raw.items():
            utc0 = float(d["utc0_j2000_s"])
            ts = np.asarray(d["t_knots_s"], dtype=np.float64)
            self._windows.append(
                (
                    utc0 + ts[0],
                    utc0 + ts[-1],
                    utc0,
                    CubicSpline(ts, np.asarray(d["r_sun_mi_m"], dtype=np.float64)),
                    CubicSpline(ts, np.asarray(d["r_earth_mi_m"], dtype=np.float64)),
                    CubicSpline(ts, np.asarray(d["q_mi_to_pam"], dtype=np.float64)),
                )
            )

    def _pick(self, utc_j2000_s: float):
        for t_lo, t_hi, utc0, cs_s, cs_e, cs_q in self._windows:
            if t_lo <= utc_j2000_s <= t_hi:
                return utc_j2000_s - utc0, cs_s, cs_e, cs_q
        raise ValueError(f"UTC J2000 time {utc_j2000_s} outside pre-fit DE440 windows")

    def eval(self, utc_j2000_s: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        dt, cs_s, cs_e, cs_q = self._pick(utc_j2000_s)
        q = np.asarray(cs_q(dt), dtype=np.float64)
        q /= np.linalg.norm(q)
        return np.asarray(cs_s(dt), dtype=np.float64), np.asarray(cs_e(dt), dtype=np.float64), q


class Grail320Handle:
    """Thin ctypes handle around `build/libgrail.so` for Lunar_03 (320x320)."""

    def __init__(self, so_path: Path = GRAIL_SO, bin_path: Path = GRAIL_BIN) -> None:
        self.lib = ctypes.CDLL(str(so_path))
        dptr = ctypes.POINTER(ctypes.c_double)
        self.lib.grail_load_bin.argtypes = [ctypes.c_char_p]
        self.lib.grail_load_bin.restype = ctypes.c_void_p
        self.lib.grail_free.argtypes = [ctypes.c_void_p]
        self.lib.grail_accel_pam.argtypes = [ctypes.c_void_p, ctypes.c_int, dptr, dptr]
        self.lib.grail_accel_pam.restype = ctypes.c_int
        self._ptr = self.lib.grail_load_bin(str(bin_path).encode("utf-8"))
        if not self._ptr:
            raise RuntimeError(f"Failed to load GRAIL binary {bin_path}")
        self._dptr = dptr
        self._r_buf = np.zeros(3, dtype=np.float64)
        self._g_buf = np.zeros(3, dtype=np.float64)
        self._r_ptr = self._r_buf.ctypes.data_as(dptr)
        self._g_ptr = self._g_buf.ctypes.data_as(dptr)

    def __del__(self) -> None:
        if getattr(self, "_ptr", None):
            self.lib.grail_free(self._ptr)
            self._ptr = None

    def accel_pam(self, n_use: int, r_pam: np.ndarray) -> np.ndarray:
        self._r_buf[:] = r_pam
        self.lib.grail_accel_pam(self._ptr, int(n_use), self._r_ptr, self._g_ptr)
        return self._g_buf.copy()


def _quat_to_dcm(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _quat_err_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    dot = abs(float(np.dot(q1 / np.linalg.norm(q1), q2 / np.linalg.norm(q2))))
    dot = min(1.0, max(-1.0, dot))
    return math.degrees(2.0 * math.acos(dot))


def _load_ref_csv(scn_dir: str, prefix: str, sim: str = "sim_07") -> dict[str, np.ndarray] | None:
    p = REF_DATA_ROOT / scn_dir / f"{prefix}_{sim}.csv"
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    t = np.array([float(r["elapsedTime_s"]) for r in rows], dtype=np.float64)
    r_mi = np.array([[float(r[f"miPosition_m_{c}"]) for c in "XYZ"] for r in rows], dtype=np.float64)
    v_mi = np.array([[float(r[f"miVelocity_m_s_{c}"]) for c in "XYZ"] for r in rows], dtype=np.float64)
    q_mi = np.array([[float(r[f"quaternionWrtMi_{c}"]) for c in ("W", "X", "Y", "Z")] for r in rows], dtype=np.float64)
    w_mi = np.array([[float(r[f"bodyAngularRateWrtMi_deg_s_{c}"]) for c in ("Roll", "Pitch", "Yaw")] for r in rows], dtype=np.float64)
    out = {"t": t, "r_mi": r_mi, "v_mi": v_mi, "q_mi": q_mi, "w_deg_s": w_mi}
    if "miSensedPositionOfSensor_m_X" in rows[0]:
        out["r_sens"] = np.array([[float(r[f"miSensedPositionOfSensor_m_{c}"]) for c in "XYZ"] for r in rows], dtype=np.float64)
        out["v_sens"] = np.array([[float(r[f"miSensedVelocityOfSensor_m_s_{c}"]) for c in "XYZ"] for r in rows], dtype=np.float64)
    return out


def run_lunar_case(
    toml_path: Path,
    plant: CPlant,
    ephem: LunarEphemeris,
    grail320: Grail320Handle | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    cfg = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    meta = cfg["case"]
    tm = cfg["time"]
    env = cfg["environment"]
    veh = cfg["vehicle"]
    ic = cfg["initial_state"]

    case_id = str(meta["id"])
    dur = float(tm["duration_s"])
    dt_out = float(tm["dt_out_s"])
    utc0 = float(tm["j2000_utc0_s"])
    grav_order = int(env["grav_order"])
    use_320 = grav_order == 320
    has_mp = bool(veh["has_moment_profile"])
    mu_c = float(env["mu_central"])
    r_sens_b = np.asarray(veh["r_sensor_b"], dtype=np.float64)

    # For 320x320, unified_lunar computes point-mass (lunar_grav_order=0) and we inject
    # the exact 320x320 delta in g_ext_mi_{x,y,z}.
    p_vec = plant.make_params(
        {
            "env_mode": 2.0,
            "aero_mode": 0.0,
            "prop_mode": 0.0,
            "qnorm_gain": 0.0,
            "mu_central": mu_c,
            "lunar_grav_order": 0.0 if use_320 else float(grav_order),
            "lunar_use_third_body": float(env["use_third_body"]),
            "use_grav_gradient": 0.0,
            "mass_kg": float(veh["mass_kg"]),
            "Ixx": float(veh["Ixx"]),
            "Iyy": float(veh["Iyy"]),
            "Izz": float(veh["Izz"]),
            "Ixy": float(veh["Ixy"]),
            "Iyz": float(veh["Iyz"]),
            "Izx": float(veh["Izx"]),
            "r_sensor_b": r_sens_b,
            "F_ctrl_bx": 0.0,
            "F_ctrl_by": 0.0,
            "F_ctrl_bz": 0.0,
            "M_ctrl_bx": 0.0,
            "M_ctrl_by": 0.0,
            "M_ctrl_bz": 0.0,
            "q_mp0": 1.0,
            "q_mp1": 0.0,
            "q_mp2": 0.0,
            "q_mp3": 0.0,
            "r_sun_mi_x": 0.0,
            "r_sun_mi_y": 0.0,
            "r_sun_mi_z": 0.0,
            "r_earth_mi_x": 0.0,
            "r_earth_mi_y": 0.0,
            "r_earth_mi_z": 0.0,
            "g_ext_mi_x": 0.0,
            "g_ext_mi_y": 0.0,
            "g_ext_mi_z": 0.0,
        }
    )

    s_qmp = plant.p_slot("q_mp0")
    s_rsun = plant.p_slot("r_sun_mi_x")
    s_rear = plant.p_slot("r_earth_mi_x")
    s_gext = plant.p_slot("g_ext_mi_x")
    s_mctrl = plant.p_slot("M_ctrl_bx")
    p_ptr = plant.dptr(p_vec)
    dx_buf = np.zeros(plant.n_state, dtype=np.float64)
    dx_ptr = plant.dptr(dx_buf)

    if use_320 and grail320 is None:
        grail320 = Grail320Handle()

    def rhs_fn(t: float, x: np.ndarray, fixed_M: np.ndarray | None = None) -> np.ndarray:
        r_sun, r_ear, q_mp = ephem.eval(utc0 + t)
        p_vec[s_qmp : s_qmp + 4] = q_mp
        p_vec[s_rsun : s_rsun + 3] = r_sun
        p_vec[s_rear : s_rear + 3] = r_ear
        if use_320:
            M_mp = _quat_to_dcm(q_mp)
            r_mi = x[:3]
            r_pam = M_mp @ r_mi
            g_pam_320 = grail320.accel_pam(320, r_pam)
            g_mi_320 = M_mp.T @ g_pam_320
            r2 = float(np.dot(r_mi, r_mi))
            g_pm = (-mu_c / (r2 * math.sqrt(r2))) * r_mi
            p_vec[s_gext : s_gext + 3] = g_mi_320 - g_pm
        if fixed_M is not None:
            p_vec[s_mctrl : s_mctrl + 3] = fixed_M
        plant.rhs_into_ptr(t, x, p_ptr, dx_ptr)
        return dx_buf.copy()

    x0 = np.concatenate(
        [
            np.asarray(ic["r_start"], dtype=np.float64),
            np.asarray(ic["v_start"], dtype=np.float64),
            np.asarray(ic["q_start"], dtype=np.float64),
            np.asarray(ic["omega_start"], dtype=np.float64),
        ]
    )
    t_eval_all = np.arange(0.0, dur + 0.5 * dt_out, dt_out)
    t0_wall = time.perf_counter()

    # Exact piecewise integration across 60 s moment discontinuities for Lunar_09b
    if has_mp:
        breaks = [0.0]
        tb = 30.0
        while tb < dur:
            breaks.append(tb)
            tb += 60.0
        breaks.append(dur)
        xs = np.zeros((13, len(t_eval_all)), dtype=np.float64)
        x_cur = x0.copy()
        for a, b in zip(breaks[:-1], breaks[1:]):
            M_seg = lunar_09b_moment(0.5 * (a + b))
            mask = (t_eval_all >= a - 1e-12) & (t_eval_all <= b + 1e-12)
            t_seg = t_eval_all[mask]
            sol = solve_ivp(
                lambda t, x, _M=M_seg: rhs_fn(t, x, _M),
                (a, b),
                x_cur,
                method="DOP853",
                dense_output=True,
                rtol=1e-12,
                atol=1e-12,
            )
            if not sol.success:
                raise RuntimeError(f"{case_id} failed on segment [{a}, {b}]: {sol.message}")
            if t_seg.size > 0:
                xs[:, mask] = sol.sol(t_seg)
            x_cur = sol.sol(b).copy()
            x_cur[6:10] /= np.linalg.norm(x_cur[6:10])
        sol_y = xs
    else:
        sol = solve_ivp(
            rhs_fn,
            (0.0, dur),
            x0,
            method="DOP853",
            t_eval=t_eval_all,
            rtol=1e-12,
            atol=1e-12,
        )
        if not sol.success:
            raise RuntimeError(f"{case_id} failed: {sol.message}")
        sol_y = sol.y

    wall_s = time.perf_counter() - t0_wall
    r_mi = sol_y[0:3, :].T
    v_mi = sol_y[3:6, :].T
    q_mi = sol_y[6:10, :].T
    q_mi /= np.linalg.norm(q_mi, axis=1, keepdims=True)
    w_rad = sol_y[10:13, :].T
    w_deg = np.degrees(w_rad)

    # Compute offset sensor position/velocity (matches RigidBody6DOF outputs)
    r_sens = np.zeros_like(r_mi)
    v_sens = np.zeros_like(v_mi)
    if np.any(r_sens_b != 0.0):
        for i in range(len(t_eval_all)):
            C_ib = _quat_to_dcm(q_mi[i])
            r_sens[i] = r_mi[i] + C_ib @ r_sens_b
            v_sens[i] = v_mi[i] + C_ib @ np.cross(w_rad[i], r_sens_b)

    metrics: dict[str, Any] = {
        "case_id": case_id,
        "body": meta["body"],
        "grav_model": env["grav_model"],
        "third_body": bool(env["use_third_body"]),
        "duration_s": dur,
        "wall_s": wall_s,
        "speedup_x": dur / max(wall_s, 1e-9),
        "n_steps": len(t_eval_all),
        "all_finite": bool(np.all(np.isfinite(sol_y))),
    }

    ref = _load_ref_csv(meta["scn_dir"], meta["file_prefix"], "sim_07")
    if ref is not None and len(ref["t"]) == len(t_eval_all):
        dr = np.linalg.norm(r_mi - ref["r_mi"], axis=1)
        dv = np.linalg.norm(v_mi - ref["v_mi"], axis=1)
        dq = np.array([_quat_err_deg(q_mi[i], ref["q_mi"][i]) for i in range(len(t_eval_all))])
        dw = np.max(np.abs(w_deg - ref["w_deg_s"]), axis=1)
        metrics["max_pos_err_m"] = float(np.max(dr))
        metrics["max_vel_err_mps"] = float(np.max(dv))
        metrics["max_att_err_deg"] = float(np.max(dq))
        metrics["max_rate_err_deg_s"] = float(np.max(dw))
        if "r_sens" in ref:
            metrics["max_sens_pos_err_m"] = float(np.max(np.linalg.norm(r_sens - ref["r_sens"], axis=1)))
            metrics["max_sens_vel_err_mps"] = float(np.max(np.linalg.norm(v_sens - ref["v_sens"], axis=1)))

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            out_dir / f"{case_id.lower()}.npz",
            t=t_eval_all,
            r_mi=r_mi,
            v_mi=v_mi,
            q_mi=q_mi,
            w_deg_s=w_deg,
            r_sens=r_sens,
            v_sens=v_sens,
        )
    return metrics


def run_all_lunar(
    out_dir: Path | None = None,
    only: set[str] | None = None,
) -> list[dict[str, Any]]:
    target = out_dir or DEFAULT_OUT_DIR
    target.mkdir(parents=True, exist_ok=True)
    plant = CPlant.from_build("unified_lunar")
    ephem = LunarEphemeris()
    grail320 = Grail320Handle()
    results = []
    for p in sorted(LUNAR_TOML_DIR.glob("lunar_*.toml")):
        if only and p.stem not in only:
            continue
        m = run_lunar_case(p, plant, ephem, grail320=grail320, out_dir=target)
        results.append(m)
        pe = f"{m['max_pos_err_m']:.3e} m" if "max_pos_err_m" in m else "n/a"
        ae = f"{m['max_att_err_deg']:.3e} deg" if "max_att_err_deg" in m else "n/a"
        print(f"  {m['case_id']:10s} [{m['grav_model']:10s} 3B={int(m['third_body'])}] wall={m['wall_s']:.3f}s  max|Δr|={pe:>12s}  max|Δθ|={ae:>12s}")
    (target / "lunar_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", help="Optional subset of lunar TOML stems (e.g. lunar_01 lunar_09b)")
    args = parser.parse_args()
    run_all_lunar(only=set(args.only) if args.only else None)
