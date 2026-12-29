"""Self-contained closed-loop GNC flight software for two-stage solid-rocket ascent.

Contains:
- **N (Navigation):** Selectable ``mekf`` (Error-State Multiplicative EKF) or ``ukf``
  (Manifold Unscented Kalman Filter / USQUE) driven directly by Rumoca-compiled
  ``StrapdownINS`` ODE (``build/libins_plant.so``) and CasADi AD Jacobians
  (``build/casadi/StrapdownINS_casadi.py``). Zero hand-coded EOMs or Jacobians.
- **G (Guidance):** Vertical launch -> pitchover & gravity turn with ballistic
  apogee trim -> pre-burnout rate nulling -> apogee-predicted coast trigger ->
  vacuum Stage 2 Powered Explicit Guidance (PEG) + GEMS excess-dV yaw weave.
- **C (Control):** Gain-scheduled, moment-normalized 2-axis TVC pointing controller
  sized for >8x bandwidth separation below the 5 Hz nozzle actuator pole.

``AscentGNCController.step`` consumes only sensor readings (IMU & GPS) and
returns ``TVCCommand``; it has zero access to true plant states.
"""

from __future__ import annotations

import ctypes
import importlib.util
import math
import subprocess
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Literal

import casadi as ca
import numpy as np
from c_plant_wrapper import CPlant
from gnc_hardware import (
    DEFAULT_GPS_POS_VRS_M,
    DEFAULT_IMU_POS_VRS_M,
    G0_STD,
    LN200S_SPEC,
    S1_BURN_S,
    S1_M_FULL,
    S1_MDOT_KG_S,
    S1_THRUST_N,
    S2_BURN_S,
    S2_ISP_S,
    S2_M_EMPTY,
    S2_M_FULL,
    S2_MDOT_KG_S,
    S2_THRUST_N,
    TR2S_LEO_LV_SPEC,
    GPSReading,
    GPSSpec,
    IMUReading,
    IMUSpec,
    inertia_yy_kgm2,
    nozzle_lever_arm_m,
    quat_to_dcm,
    sensor_lever_arm_b,
)
from ic_builder import MU_WGS84, OMEGA_E, RE_WGS84

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_DIR = REPO_ROOT / "build"

NavFilterKind = Literal["mekf", "ukf"]


class GNCPhase(IntEnum):
    S1_BURN = 0
    COAST = 1
    S2_BURN = 2
    ORBIT = 3


@dataclass
class TVCCommand:
    """Flight-computer output command sent to the TVC actuator and staging logic."""

    stage1_cmd: float
    stage2_cmd: float
    staged_cmd: float
    delta_cmd_rad: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    phase: GNCPhase = GNCPhase.S1_BURN
    u_thrust_eci: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0], dtype=np.float64))
    psi_gems_rad: float = 0.0


# ---------------------------------------------------------------------------
# SO(3) / Manifold Utilities on R^3 x R^3 x SO(3) x R^6
# ---------------------------------------------------------------------------


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of scalar-first quaternions [w, x, y, z]."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_norm(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-15:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    inv = -1.0 / n if w < 0.0 else 1.0 / n
    return np.array([w * inv, x * inv, y * inv, z * inv], dtype=np.float64)


def so3_exp(theta: np.ndarray) -> np.ndarray:
    """Rotation vector ``theta`` [rad] -> unit quaternion [w, x, y, z]."""
    tx, ty, tz = float(theta[0]), float(theta[1]), float(theta[2])
    ang = math.sqrt(tx * tx + ty * ty + tz * tz)
    if ang < 1e-10:
        hx, hy, hz = 0.5 * tx, 0.5 * ty, 0.5 * tz
        n = math.sqrt(1.0 + hx * hx + hy * hy + hz * hz)
        return np.array([1.0 / n, hx / n, hy / n, hz / n], dtype=np.float64)
    half_ang = 0.5 * ang
    s = math.sin(half_ang) / ang
    return np.array([math.cos(half_ang), tx * s, ty * s, tz * s], dtype=np.float64)


def so3_log(q: np.ndarray) -> np.ndarray:
    """Unit quaternion [w, x, y, z] -> shortest-path rotation vector [rad]."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-15:
        return np.zeros(3, dtype=np.float64)
    inv = -1.0 / n if w < 0.0 else 1.0 / n
    qw, qx, qy, qz = w * inv, x * inv, y * inv, z * inv
    vnorm = math.sqrt(qx * qx + qy * qy + qz * qz)
    if vnorm < 1e-12:
        return np.array([2.0 * qx, 2.0 * qy, 2.0 * qz], dtype=np.float64)
    scale = 2.0 * math.atan2(vnorm, qw) / vnorm
    return np.array([qx * scale, qy * scale, qz * scale], dtype=np.float64)


def boxplus(x: np.ndarray, dx: np.ndarray) -> np.ndarray:
    """Retraction on R^3 x R^3 x SO(3) x R^6: 16-state nominal + 15-state error."""
    out = np.empty(16, dtype=np.float64)
    out[0:6] = x[0:6] + dx[0:6]
    dq = so3_exp(dx[6:9])
    w1, x1, y1, z1 = float(x[6]), float(x[7]), float(x[8]), float(x[9])
    w2, x2, y2, z2 = float(dq[0]), float(dq[1]), float(dq[2]), float(dq[3])
    qw = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    qx = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    qy = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    qz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    inv = -1.0 / n if qw < 0.0 else 1.0 / n
    out[6], out[7], out[8], out[9] = qw * inv, qx * inv, qy * inv, qz * inv
    out[10:16] = x[10:16] + dx[9:15]
    return out


def boxminus(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Inverse retraction on R^3 x R^3 x SO(3) x R^6: 16-state diff -> 15-state error."""
    out = np.empty(15, dtype=np.float64)
    out[0:6] = x1[0:6] - x2[0:6]
    w1, x_1, y_1, z_1 = float(x2[6]), -float(x2[7]), -float(x2[8]), -float(x2[9])
    w2, x_2, y_2, z_2 = float(x1[6]), float(x1[7]), float(x1[8]), float(x1[9])
    qw = w1 * w2 - x_1 * x_2 - y_1 * y_2 - z_1 * z_2
    qx = w1 * x_2 + x_1 * w2 + y_1 * z_2 - z_1 * y_2
    qy = w1 * y_2 - x_1 * z_2 + y_1 * w2 + z_1 * x_2
    qz = w1 * z_2 + x_1 * y_2 - y_1 * x_2 + z_1 * w2
    if qw < 0.0:
        qw, qx, qy, qz = -qw, -qx, -qy, -qz
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n > 1e-15:
        inv = 1.0 / n
        qw, qx, qy, qz = qw * inv, qx * inv, qy * inv, qz * inv
    vnorm = math.sqrt(qx * qx + qy * qy + qz * qz)
    if vnorm < 1e-12:
        out[6], out[7], out[8] = 2.0 * qx, 2.0 * qy, 2.0 * qz
    else:
        scale = 2.0 * math.atan2(vnorm, qw) / vnorm
        out[6], out[7], out[8] = qx * scale, qy * scale, qz * scale
    out[9:15] = x1[10:16] - x2[10:16]
    return out


def _ca_quat_mul(q1: ca.MX, q2: ca.MX) -> ca.MX:
    w1, x1, y1, z1 = q1[0], q1[1], q1[2], q1[3]
    w2, x2, y2, z2 = q2[0], q2[1], q2[2], q2[3]
    return ca.vertcat(
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def _ca_boxplus(x: ca.MX, dx: ca.MX) -> ca.MX:
    """Differentiable CasADi retraction exact to 2nd order around dx = 0."""
    th = dx[6:9]
    th2 = ca.dot(th, th)
    # Taylor expansion around 0 avoids 0/0 NaN in CasADi AD Jacobian evaluation
    w = 1.0 - th2 / 8.0
    s = 0.5 - th2 / 48.0
    dq = ca.vertcat(w, th[0] * s, th[1] * s, th[2] * s)
    qn = _ca_quat_mul(x[6:10], dq)
    qn = qn / ca.sqrt(ca.dot(qn, qn) + 1e-30)
    return ca.vertcat(x[0:6] + dx[0:6], qn, x[10:16] + dx[9:15])


def _ca_boxminus(x1: ca.MX, x2: ca.MX) -> ca.MX:
    """Differentiable CasADi inverse retraction exact around x1 = x2."""
    q2_conj = ca.vertcat(x2[6], -x2[7], -x2[8], -x2[9])
    dq = _ca_quat_mul(q2_conj, x1[6:10])
    sgn = ca.if_else(dq[0] < 0.0, -1.0, 1.0)
    qw = sgn * dq[0]
    qv = sgn * dq[1:4]
    # 2 * atan2(|qv|, qw) / |qv| * qv -> smooth 2 * qv / qw near identity
    dtheta = (2.0 / (qw + 1e-30)) * qv
    return ca.vertcat(x1[0:6] - x2[0:6], dtheta, x1[10:16] - x2[10:16])


# ---------------------------------------------------------------------------
# Rumoca StrapdownINS Backend (C99 ODE + CasADi AD Jacobians / C-compiled)
# ---------------------------------------------------------------------------


def _load_casadi_ins_module(casadi_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("rumoca_ins_casadi", casadi_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load CasADi module from {casadi_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_casadi_gps_fn(casadi_path: Path, r_gps_slot: int, v_gps_slot: int) -> ca.Function:
    """Build CasADi GPS observation function directly from Rumoca StrapdownINS_casadi.py.

    Reuses the exact algebraic assignments emitted by Rumoca inside ``_build_rhs``
    so there is zero duplication of lever-arm kinematics or frame transforms.
    """
    src = casadi_path.read_text(encoding="utf-8")
    target = "xdot = ca.vertcat(*out)\n\treturn ca.Function('rhs', [t, x, u, p], [xdot], ['t', 'x', 'u', 'p'], ['xdot'])"
    if target not in src:
        raise ValueError(f"Unexpected Rumoca CasADi export structure in {casadi_path}")
    obs_expr = ", ".join(
        [f"y[{r_gps_slot + i}]" for i in range(3)] + [f"y[{v_gps_slot + i}]" for i in range(3)]
    )
    patched = src.replace(
        target,
        f"z_gps = ca.vertcat({obs_expr})\n\treturn ca.Function('h_gps', [t, x, u, p], [z_gps], ['t', 'x', 'u', 'p'], ['z_gps'])",
    )
    ns: dict[str, Any] = {}
    exec(compile(patched, f"{casadi_path}#h_gps", "exec"), ns)  # noqa: S102
    return ns["rhs"]


class RumocaINSBackend:
    """Shared Rumoca-generated C99 ODE and CasADi AD Jacobian backend for MEKF and UKF."""

    def __init__(self, build_dir: Path = BUILD_DIR, compile_c_jac: bool = True) -> None:
        self.build_dir = Path(build_dir)
        self.plant = CPlant.from_build("ins", build_dir=self.build_dir)
        self.r_gps_slot = self.plant.y_slot("r_gps_eci")
        self.v_gps_slot = self.plant.y_slot("v_gps_eci")
        self.p_r_gps_slot = self.plant.p_slot("r_gps_wrt_imu_b")
        self.p_inv_tau_bg = self.plant.p_slot("inv_tau_bg")
        self.p_inv_tau_ba = self.plant.p_slot("inv_tau_ba")
        self.p_qnorm = self.plant.p_slot("qnorm_gain")
        self.p_j2 = self.plant.p_slot("gravity_j2_scale")
        self.p_u_slots = [
            self.plant.p_slot(k)
            for k in ("f_imu_bx", "f_imu_by", "f_imu_bz", "omega_imu_bx", "omega_imu_by", "omega_imu_bz")
        ]

        casadi_path = self.build_dir / "casadi" / "StrapdownINS_casadi.py"
        mod = _load_casadi_ins_module(casadi_path)
        self.n_p = int(mod.N_P)
        self.rhs_ca: ca.Function = mod.rhs
        self.h_gps_ca: ca.Function = _build_casadi_gps_fn(casadi_path, self.r_gps_slot, self.v_gps_slot)

        # Build CasADi AD discrete-step error-state Jacobians (Phi_15, Gamma_15) & H_6x15
        self.phi_gamma_fn, self.h_jac_fn = self._build_ad_functions()
        self._c_jac_lib = self._load_or_compile_c_jac() if compile_c_jac else None
        self._init_c_jac_buffers()

        # Reusable buffers for fast C99 stepping
        self._p_work = self.plant.default_p.copy()
        self._p_ptr = self.plant.dptr(self._p_work)

    def _build_ad_functions(self) -> tuple[ca.Function, ca.Function]:
        t = ca.MX.sym("t")
        dt = ca.MX.sym("dt")
        x = ca.MX.sym("x", 16)
        u = ca.MX.sym("u", 6)
        p = ca.MX.sym("p", self.n_p)
        dx = ca.MX.sym("dx", 15)
        wu = ca.MX.sym("wu", 6)

        def rk2_step(xc: ca.MX, uc: ca.MX) -> ca.MX:
            k1 = self.rhs_ca(t, xc, uc, p)
            xm = xc + 0.5 * dt * k1
            k2 = self.rhs_ca(t + 0.5 * dt, xm, uc, p)
            return xc + dt * k2

        x_nom_next = rk2_step(x, u)
        x_pert_next = rk2_step(_ca_boxplus(x, dx), u + wu)
        err_next = _ca_boxminus(x_pert_next, x_nom_next)

        phi_expr = ca.densify(ca.substitute(ca.jacobian(err_next, dx), ca.vertcat(dx, wu), ca.DM.zeros(21)))
        gam_expr = ca.densify(ca.substitute(ca.jacobian(err_next, wu), ca.vertcat(dx, wu), ca.DM.zeros(21)))
        phi_gam_fn = ca.Function(
            "ins_phi_gamma",
            [t, dt, x, u, p],
            [phi_expr, gam_expr],
            ["t", "dt", "x", "u", "p"],
            ["Phi", "Gamma"],
        )

        z_pert = self.h_gps_ca(t, _ca_boxplus(x, dx), u, p)
        h_expr = ca.densify(ca.substitute(ca.jacobian(z_pert, dx), dx, ca.DM.zeros(15)))
        h_jac_fn = ca.Function(
            "ins_h_jac",
            [t, x, u, p],
            [h_expr],
            ["t", "x", "u", "p"],
            ["H"],
        )
        return phi_gam_fn, h_jac_fn

    def _load_or_compile_c_jac(self) -> ctypes.CDLL | None:
        c_dir = self.build_dir / "c_ins_jac"
        so_path = self.build_dir / "libins_mekf_jac.so"
        c_path = c_dir / "ins_mekf_jac.c"
        casadi_src = self.build_dir / "casadi" / "StrapdownINS_casadi.py"
        try:
            need_build = not so_path.exists()
            if not need_build and casadi_src.exists():
                need_build = casadi_src.stat().st_mtime > so_path.stat().st_mtime
            if not need_build:
                # Rebuild if existing library predates dense output generation
                chk = ctypes.CDLL(str(so_path))
                chk.ins_phi_gamma_sparsity_out.restype = ctypes.POINTER(ctypes.c_longlong)
                chk.ins_phi_gamma_sparsity_out.argtypes = [ctypes.c_int]
                sp0 = chk.ins_phi_gamma_sparsity_out(0)
                nrow, ncol = int(sp0[0]), int(sp0[1])
                nnz = int(sp0[2 + ncol])
                if nnz != nrow * ncol:
                    need_build = True
            if need_build:
                c_dir.mkdir(parents=True, exist_ok=True)
                gen = ca.CodeGenerator("ins_mekf_jac.c", {"with_header": True})
                gen.add(self.phi_gamma_fn)
                gen.add(self.h_jac_fn)
                gen.generate(str(c_dir) + "/")
                subprocess.run(
                    ["gcc", "-O3", "-fPIC", "-shared", str(c_path), "-lm", "-o", str(so_path)],
                    check=True,
                )
            lib = ctypes.CDLL(str(so_path))
            dptr = ctypes.POINTER(ctypes.c_double)
            cptr_ptr = ctypes.POINTER(dptr)
            i64_ptr = ctypes.POINTER(ctypes.c_longlong)
            for fn_name in ("ins_phi_gamma", "ins_h_jac"):
                fn = getattr(lib, fn_name)
                fn.argtypes = [cptr_ptr, cptr_ptr, i64_ptr, dptr, ctypes.c_int]
                fn.restype = ctypes.c_int
                wk = getattr(lib, f"{fn_name}_work")
                wk.argtypes = [i64_ptr, i64_ptr, i64_ptr, i64_ptr]
                wk.restype = ctypes.c_int
            return lib
        except (OSError, subprocess.SubprocessError, AttributeError, RuntimeError):
            return None

    def _init_c_jac_buffers(self) -> None:
        self._dptr = ctypes.POINTER(ctypes.c_double)
        if self._c_jac_lib is None:
            return

        def _alloc(fn_name: str) -> tuple[Any, Any, Any, Any]:
            sz_arg = ctypes.c_longlong(0)
            sz_res = ctypes.c_longlong(0)
            sz_iw = ctypes.c_longlong(0)
            sz_w = ctypes.c_longlong(0)
            getattr(self._c_jac_lib, f"{fn_name}_work")(
                ctypes.byref(sz_arg),
                ctypes.byref(sz_res),
                ctypes.byref(sz_iw),
                ctypes.byref(sz_w),
            )
            args = (self._dptr * max(int(sz_arg.value), 1))()
            res = (self._dptr * max(int(sz_res.value), 1))()
            iw = (ctypes.c_longlong * max(int(sz_iw.value), 1))()
            w = (ctypes.c_double * max(int(sz_w.value), 1))()
            return args, res, iw, w

        self._pg_args, self._pg_res, self._pg_iw, self._pg_w = _alloc("ins_phi_gamma")
        self._hj_args, self._hj_res, self._hj_iw, self._hj_w = _alloc("ins_h_jac")
        self._t_buf = np.zeros(1, dtype=np.float64)
        self._dt_buf = np.zeros(1, dtype=np.float64)
        self._x_buf = np.zeros(16, dtype=np.float64)
        self._u_buf = np.zeros(6, dtype=np.float64)
        self._p_ca_buf = np.zeros(self.n_p, dtype=np.float64)
        self._phi_f = np.zeros((15, 15), dtype=np.float64, order="F")
        self._gam_f = np.zeros((15, 6), dtype=np.float64, order="F")
        self._h_f = np.zeros((6, 15), dtype=np.float64, order="F")

        dptr = self._dptr
        self._pg_args[0] = self._t_buf.ctypes.data_as(dptr)
        self._pg_args[1] = self._dt_buf.ctypes.data_as(dptr)
        self._pg_args[2] = self._x_buf.ctypes.data_as(dptr)
        self._pg_args[3] = self._u_buf.ctypes.data_as(dptr)
        self._pg_args[4] = self._p_ca_buf.ctypes.data_as(dptr)
        self._pg_res[0] = self._phi_f.ctypes.data_as(dptr)
        self._pg_res[1] = self._gam_f.ctypes.data_as(dptr)

        self._hj_args[0] = self._t_buf.ctypes.data_as(dptr)
        self._hj_args[1] = self._x_buf.ctypes.data_as(dptr)
        self._hj_args[2] = self._u_buf.ctypes.data_as(dptr)
        self._hj_args[3] = self._p_ca_buf.ctypes.data_as(dptr)
        self._hj_res[0] = self._h_f.ctypes.data_as(dptr)

    def make_params(
        self,
        r_gps_wrt_imu_b: np.ndarray,
        tau_bg_s: float,
        tau_ba_s: float,
        gravity_j2_scale: float = 1.0,
    ) -> np.ndarray:
        return self.plant.make_params(
            {
                "r_gps_wrt_imu_b": r_gps_wrt_imu_b,
                "inv_tau_bg": 1.0 / tau_bg_s,
                "inv_tau_ba": 1.0 / tau_ba_s,
                "qnorm_gain": 0.0,
                "gravity_j2_scale": gravity_j2_scale,
            }
        )

    def _set_u(self, p_base: np.ndarray, u: np.ndarray) -> None:
        self._p_work[:] = p_base
        for i, slot in enumerate(self.p_u_slots):
            self._p_work[slot] = float(u[i])

    def step_rk4(self, t: float, dt: float, x: np.ndarray, u: np.ndarray, p_base: np.ndarray) -> np.ndarray:
        """Advance 16-state StrapdownINS via Rumoca C99 RK4 + quaternion renormalization."""
        self._set_u(p_base, u)
        k1 = self.plant.rhs_ptr(t, x, self._p_ptr)
        k2 = self.plant.rhs_ptr(t + 0.5 * dt, x + 0.5 * dt * k1, self._p_ptr)
        k3 = self.plant.rhs_ptr(t + 0.5 * dt, x + 0.5 * dt * k2, self._p_ptr)
        k4 = self.plant.rhs_ptr(t + dt, x + dt * k3, self._p_ptr)
        x_next = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        x_next[6:10] = quat_norm(x_next[6:10])
        return x_next

    def step_rk2(self, t: float, dt: float, x: np.ndarray, u: np.ndarray, p_base: np.ndarray) -> np.ndarray:
        """Advance 16-state StrapdownINS via Rumoca C99 RK2 (midpoint)."""
        self._set_u(p_base, u)
        k1 = self.plant.rhs_ptr(t, x, self._p_ptr)
        k2 = self.plant.rhs_ptr(t + 0.5 * dt, x + 0.5 * dt * k1, self._p_ptr)
        x_next = x + dt * k2
        x_next[6:10] = quat_norm(x_next[6:10])
        return x_next

    def step_rk2_batch(
        self,
        t: float,
        dt: float,
        xs: np.ndarray,
        u: np.ndarray,
        p_base: np.ndarray,
    ) -> np.ndarray:
        """Advance a batch of ``(N, 16)`` StrapdownINS states via Rumoca C99 RK2."""
        self._set_u(p_base, u)
        rhs = self.plant._rhs
        y_buf = self.plant._y_buf
        y_ptr = self.plant._y_ptr
        dx_buf = self.plant._dx_buf
        dx_ptr = self.plant._dx_ptr
        p_ptr = self._p_ptr
        t0 = float(t)
        tm = t0 + 0.5 * dt
        half_dt = 0.5 * dt
        n_pts = xs.shape[0]
        out = np.empty_like(xs)
        for i in range(n_pts):
            xi = xs[i]
            y_buf[:16] = xi
            rhs(t0, y_ptr, p_ptr, dx_ptr)
            y_buf[:16] = xi + half_dt * dx_buf
            rhs(tm, y_ptr, p_ptr, dx_ptr)
            out[i] = xi + dt * dx_buf
        # Vectorized quaternion normalization + positive scalar hemisphere
        q = out[:, 6:10]
        qn = np.linalg.norm(q, axis=1, keepdims=True)
        q /= np.where(qn > 1e-15, qn, 1.0)
        flip = q[:, 0] < 0.0
        if np.any(flip):
            q[flip] = -q[flip]
        return out

    def h_gps(self, t: float, x: np.ndarray, u: np.ndarray, p_base: np.ndarray) -> np.ndarray:
        """Evaluate predicted GPS antenna ``[r_gps_eci, v_gps_eci]`` via Rumoca C99."""
        self._set_u(p_base, u)
        y = self.plant.refresh_ptr(t, x, self._p_ptr)
        return np.concatenate(
            [y[self.r_gps_slot : self.r_gps_slot + 3], y[self.v_gps_slot : self.v_gps_slot + 3]]
        ).copy()

    def h_gps_batch(
        self,
        t: float,
        xs: np.ndarray,
        u: np.ndarray,
        p_base: np.ndarray,
    ) -> np.ndarray:
        """Evaluate predicted GPS ``[r_gps_eci, v_gps_eci]`` for a batch ``(N, 16)`` via Rumoca C99."""
        self._set_u(p_base, u)
        refresh = self.plant._refresh
        y_buf = self.plant._y_buf
        y_ptr = self.plant._y_ptr
        p_ptr = self._p_ptr
        r_s = self.r_gps_slot
        v_s = self.v_gps_slot
        t0 = float(t)
        out = np.empty((xs.shape[0], 6), dtype=np.float64)
        for i in range(xs.shape[0]):
            y_buf[:16] = xs[i]
            refresh(t0, y_ptr, p_ptr)
            out[i, 0:3] = y_buf[r_s : r_s + 3]
            out[i, 3:6] = y_buf[v_s : v_s + 3]
        return out

    def phi_gamma(
        self,
        t: float,
        dt: float,
        x: np.ndarray,
        u: np.ndarray,
        p_base: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact CasADi AD discrete error-state transition ``Phi_15`` and noise ``Gamma_15``."""
        if self._c_jac_lib is not None:
            self._t_buf[0] = float(t)
            self._dt_buf[0] = float(dt)
            self._x_buf[:] = x
            self._u_buf[:] = u
            self._p_ca_buf[:] = p_base[: self.n_p]
            rc = self._c_jac_lib.ins_phi_gamma(
                self._pg_args, self._pg_res, self._pg_iw, self._pg_w, 0
            )
            if rc != 0:
                raise RuntimeError(f"ins_phi_gamma C kernel returned {rc}")
            return np.array(self._phi_f, dtype=np.float64, order="C"), np.array(
                self._gam_f, dtype=np.float64, order="C"
            )
        p_ca = np.ascontiguousarray(p_base[: self.n_p], dtype=np.float64)
        phi, gam = self.phi_gamma_fn(t, dt, x, u, p_ca)
        return np.array(phi, dtype=np.float64), np.array(gam, dtype=np.float64)

    def h_jac(self, t: float, x: np.ndarray, u: np.ndarray, p_base: np.ndarray) -> np.ndarray:
        """Exact CasADi AD GPS measurement Jacobian ``H_6x15``."""
        if self._c_jac_lib is not None:
            self._t_buf[0] = float(t)
            self._x_buf[:] = x
            self._u_buf[:] = u
            self._p_ca_buf[:] = p_base[: self.n_p]
            rc = self._c_jac_lib.ins_h_jac(
                self._hj_args, self._hj_res, self._hj_iw, self._hj_w, 0
            )
            if rc != 0:
                raise RuntimeError(f"ins_h_jac C kernel returned {rc}")
            return np.array(self._h_f, dtype=np.float64, order="C")
        p_ca = np.ascontiguousarray(p_base[: self.n_p], dtype=np.float64)
        return np.array(self.h_jac_fn(t, x, u, p_ca), dtype=np.float64)



def _ensure_psd(P: np.ndarray, min_eig: float = 1e-18) -> np.ndarray:
    Ps = 0.5 * (P + P.T)
    try:
        np.linalg.cholesky(Ps)
        return Ps
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(Ps)
        vals = np.maximum(vals, min_eig)
        return 0.5 * ((vecs * vals) @ vecs.T + ((vecs * vals) @ vecs.T).T)


def _build_ins_covariances(
    imu_spec: IMUSpec,
    gps_spec: GPSSpec,
    dt_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build ``(P0, Q_u_cont_scaled, Q_b_density, R_gps)`` from LN-200S and TR-2S specs."""
    p0_diag = np.array(
        [
            2.0**2, 2.0**2, 2.0**2,  # r_imu [m^2]
            0.2**2, 0.2**2, 0.2**2,  # v_imu [(m/s)^2]
            math.radians(0.25) ** 2, math.radians(0.25) ** 2, math.radians(0.25) ** 2,  # att [rad^2]
            (2.0 * imu_spec.gyro_bias_repeat_rad_s) ** 2,
            (2.0 * imu_spec.gyro_bias_repeat_rad_s) ** 2,
            (2.0 * imu_spec.gyro_bias_repeat_rad_s) ** 2,
            (2.0 * imu_spec.accel_bias_repeat_mps2) ** 2,
            (2.0 * imu_spec.accel_bias_repeat_mps2) ** 2,
            (2.0 * imu_spec.accel_bias_repeat_mps2) ** 2,
        ],
        dtype=np.float64,
    )
    # Discrete-equivalent IMU input noise variance over step dt_s (scaled by fs = 1/dt_s)
    # Include modest conservatism for unmodeled scale-factor/vibration error (~3x white floor)
    fs = 1.0 / max(dt_s, 1e-6)
    sig_a = 3.0 * imu_spec.accel_vrw_mps2_sqrthz * math.sqrt(fs)
    sig_g = 3.0 * imu_spec.gyro_arw_rad_s_sqrthz * math.sqrt(fs)
    q_u = np.diag([sig_a**2, sig_a**2, sig_a**2, sig_g**2, sig_g**2, sig_g**2])

    # Bias random-walk / Gauss-Markov process noise density
    q_bg = 2.0 * (imu_spec.gyro_bias_instab_rad_s**2) / imu_spec.gyro_bias_tau_s
    q_ba = 2.0 * (imu_spec.accel_bias_instab_mps2**2) / imu_spec.accel_bias_tau_s
    q_b = np.zeros((15, 15), dtype=np.float64)
    q_b[9, 9] = q_b[10, 10] = q_b[11, 11] = q_bg
    q_b[12, 12] = q_b[13, 13] = q_b[14, 14] = q_ba

    # GPS measurement noise covariance inflated for unmodeled time-correlated bias
    # (tau = 60 s at 5 Hz -> effective sample correlation requires inflating R_pos)
    corr_factor = max(1.0, gps_spec.pos_bias_tau_s * gps_spec.rate_hz / 4.0)
    r_pos_var = gps_spec.pos_noise_m**2 + (gps_spec.pos_bias_sigma_m**2) * corr_factor
    r_vel_var = (2.0 * gps_spec.vel_noise_mps) ** 2
    r_gps = np.diag([r_pos_var, r_pos_var, r_pos_var, r_vel_var, r_vel_var, r_vel_var])
    return np.diag(p0_diag), q_u, q_b, r_gps


# ---------------------------------------------------------------------------
# Navigation Filters: ErrorStateMEKF and ManifoldUKF
# ---------------------------------------------------------------------------


class _BaseINSFilter:
    """Common IMU-origin 16-state nominal / 15-state error covariance interface."""

    def __init__(
        self,
        backend: RumocaINSBackend,
        x0_imu: np.ndarray,
        imu_spec: IMUSpec = LN200S_SPEC,
        gps_spec: GPSSpec = TR2S_LEO_LV_SPEC,
        dt_nom_s: float = 0.005,
        P0: np.ndarray | None = None,
    ) -> None:
        self.backend = backend
        self.imu_spec = imu_spec
        self.gps_spec = gps_spec
        self.x = np.asarray(x0_imu, dtype=np.float64).copy()
        self.x[6:10] = quat_norm(self.x[6:10])
        # Fixed structural lever arm: r_gps/imu = r_gps/cm - r_imu/cm
        self.r_gps_wrt_imu_b = np.array(
            [
                imu_spec.pos_vrs_m[0] - gps_spec.pos_vrs_m[0],
                gps_spec.pos_vrs_m[1] - imu_spec.pos_vrs_m[1],
                gps_spec.pos_vrs_m[2] - imu_spec.pos_vrs_m[2],
            ],
            dtype=np.float64,
        )
        self.p_base = backend.make_params(
            self.r_gps_wrt_imu_b,
            tau_bg_s=imu_spec.gyro_bias_tau_s,
            tau_ba_s=imu_spec.accel_bias_tau_s,
        )
        p0_def, self._q_u_ref, self._q_b_dens, self.R_gps = _build_ins_covariances(imu_spec, gps_spec, dt_nom_s)
        self._dt_ref = dt_nom_s
        self._accel_sf_ma_var = (imu_spec.accel_sf_ppm * 1e-6) ** 2 + (imu_spec.accel_misalign_mrad * 1e-3) ** 2
        self._gyro_sf_ma_var = (imu_spec.gyro_sf_ppm * 1e-6) ** 2 + (imu_spec.gyro_misalign_mrad * 1e-3) ** 2
        self.P = p0_def if P0 is None else np.asarray(P0, dtype=np.float64).copy()
        self._last_u = np.zeros(6, dtype=np.float64)

    def _q_u_for_dt(self, dt_s: float, u: np.ndarray | None = None) -> np.ndarray:
        if dt_s <= 0.0:
            return np.zeros((6, 6), dtype=np.float64)
        q_u = self._q_u_ref * (self._dt_ref / dt_s)
        if u is not None:
            # Underweighting for unmodeled scale-factor & misalignment during high-g / high-rate flight
            f2 = float(u[0] * u[0] + u[1] * u[1] + u[2] * u[2])
            w2 = float(u[3] * u[3] + u[4] * u[4] + u[5] * u[5])
            if f2 > 1.0:
                da = self._accel_sf_ma_var * f2 * (1.0 / max(dt_s, 1e-4))
                q_u[0, 0] += da
                q_u[1, 1] += da
                q_u[2, 2] += da
            if w2 > 1e-6:
                dg = self._gyro_sf_ma_var * w2 * (1.0 / max(dt_s, 1e-4))
                q_u[3, 3] += dg
                q_u[4, 4] += dg
                q_u[5, 5] += dg
        return q_u

    def _q_b_for_dt(self, dt_s: float) -> np.ndarray:
        return self._q_b_dens * max(dt_s, 0.0)

    @property
    def state(self) -> np.ndarray:
        return self.x.copy()

    @property
    def cov(self) -> np.ndarray:
        return self.P.copy()

    def cm_state(
        self,
        mass_kg: float,
        staged: bool,
        omega_meas_b: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Convert IMU-origin estimate to instantaneous vehicle CM frame."""
        c_ib = quat_to_dcm(self.x[6:10])
        w_raw = self._last_u[3:6] if omega_meas_b is None else omega_meas_b
        w_corr = w_raw - self.x[10:13]
        r_imu_b = sensor_lever_arm_b(self.imu_spec.pos_vrs_m, mass_kg, staged)
        wx, wy, wz = float(w_corr[0]), float(w_corr[1]), float(w_corr[2])
        rx, ry, rz = float(r_imu_b[0]), float(r_imu_b[1]), float(r_imu_b[2])
        w_x_r = np.array([wy * rz - wz * ry, wz * rx - wx * rz, wx * ry - wy * rx], dtype=np.float64)
        r_cm = self.x[0:3] - c_ib @ r_imu_b
        v_cm = self.x[3:6] - c_ib @ w_x_r
        return r_cm, v_cm, self.x[6:10].copy(), w_corr


class ErrorStateMEKF(_BaseINSFilter):
    """15-state Error-State Multiplicative EKF driven by Rumoca ODE & CasADi AD."""

    def predict(self, t_s: float, dt_s: float, imu: IMUReading) -> None:
        u = np.concatenate([imu.f_meas_b, imu.omega_meas_b])
        self._last_u = u
        phi, gam = self.backend.phi_gamma(t_s, dt_s, self.x, u, self.p_base)
        self.x = self.backend.step_rk2(t_s, dt_s, self.x, u, self.p_base)
        q_d = gam @ self._q_u_for_dt(dt_s, u) @ gam.T + self._q_b_for_dt(dt_s)
        p_new = phi @ self.P @ phi.T + q_d
        self.P = 0.5 * (p_new + p_new.T)

    def update_gps(self, t_s: float, gps: GPSReading) -> np.ndarray | None:
        if not gps.valid:
            return None
        z = np.concatenate([gps.r_gps_eci, gps.v_gps_eci])
        z_hat = self.backend.h_gps(t_s, self.x, self._last_u, self.p_base)
        innov = z - z_hat
        h_mat = self.backend.h_jac(t_s, self.x, self._last_u, self.p_base)
        s_mat = h_mat @ self.P @ h_mat.T + self.R_gps
        k_gain = np.linalg.solve(s_mat, h_mat @ self.P).T
        dx = k_gain @ innov
        self.x = boxplus(self.x, dx)
        i_kh = np.eye(15, dtype=np.float64) - k_gain @ h_mat
        # Joseph-form covariance update guarantees symmetry and PSD stability
        self.P = _ensure_psd(i_kh @ self.P @ i_kh.T + k_gain @ self.R_gps @ k_gain.T)
        return innov


class ManifoldUKF(_BaseINSFilter):
    """15-state Manifold Unscented Kalman Filter (USQUE) using Rumoca C99 ODE."""

    def __init__(
        self,
        backend: RumocaINSBackend,
        x0_imu: np.ndarray,
        imu_spec: IMUSpec = LN200S_SPEC,
        gps_spec: GPSSpec = TR2S_LEO_LV_SPEC,
        dt_nom_s: float = 0.005,
        P0: np.ndarray | None = None,
        alpha: float = 1.0,
        beta: float = 2.0,
        kappa: float = 1.0,
    ) -> None:
        super().__init__(backend, x0_imu, imu_spec, gps_spec, dt_nom_s, P0)
        n = 15
        lam = alpha * alpha * (n + kappa) - n
        self._scale = math.sqrt(n + lam)
        self._wm = np.full(2 * n + 1, 0.5 / (n + lam), dtype=np.float64)
        self._wc = np.full(2 * n + 1, 0.5 / (n + lam), dtype=np.float64)
        self._wm[0] = lam / (n + lam)
        self._wc[0] = lam / (n + lam) + (1.0 - alpha * alpha + beta)

    def _sigma_points(self) -> np.ndarray:
        ps = 0.5 * (self.P + self.P.T)
        try:
            chol = np.linalg.cholesky(ps)
        except np.linalg.LinAlgError:
            vals, vecs = np.linalg.eigh(ps)
            vals = np.maximum(vals, 1e-18)
            ps = 0.5 * ((vecs * vals) @ vecs.T + ((vecs * vals) @ vecs.T).T)
            chol = np.linalg.cholesky(ps)
        sqrt_p = chol * self._scale  # (15, 15)
        n = 15
        dx = np.zeros((2 * n + 1, n), dtype=np.float64)
        dx[1 : n + 1] = sqrt_p.T
        dx[n + 1 :] = -sqrt_p.T

        sigmas = np.empty((2 * n + 1, 16), dtype=np.float64)
        sigmas[:, 0:6] = self.x[0:6] + dx[:, 0:6]
        sigmas[:, 10:16] = self.x[10:16] + dx[:, 9:15]

        # Vectorized so3_exp + Hamilton product
        th = dx[:, 6:9]
        ang = np.linalg.norm(th, axis=1)
        half = 0.5 * ang
        small = ang < 1e-10
        s = np.where(small, 0.5, np.sin(half) / np.where(small, 1.0, ang))
        dq_w = np.where(small, 1.0, np.cos(half))
        dq_x = th[:, 0] * s
        dq_y = th[:, 1] * s
        dq_z = th[:, 2] * s
        w1, x1, y1, z1 = self.x[6], self.x[7], self.x[8], self.x[9]
        qw = w1 * dq_w - x1 * dq_x - y1 * dq_y - z1 * dq_z
        qx = w1 * dq_x + x1 * dq_w + y1 * dq_z - z1 * dq_y
        qy = w1 * dq_y - x1 * dq_z + y1 * dq_w + z1 * dq_x
        qz = w1 * dq_z + x1 * dq_y - y1 * dq_x + z1 * dq_w
        qn = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        inv = np.where(qw < 0.0, -1.0, 1.0) / np.where(qn > 1e-15, qn, 1.0)
        sigmas[:, 6] = qw * inv
        sigmas[:, 7] = qx * inv
        sigmas[:, 8] = qy * inv
        sigmas[:, 9] = qz * inv
        return sigmas

    @staticmethod
    def _so3_log_batch(qs: np.ndarray, q_ref: np.ndarray) -> np.ndarray:
        """Compute ``so3_log(conj(q_ref) * q_i)`` for a batch ``qs`` of shape ``(N, 4)``."""
        w1, x1, y1, z1 = q_ref[0], -q_ref[1], -q_ref[2], -q_ref[3]
        w2, x2, y2, z2 = qs[:, 0], qs[:, 1], qs[:, 2], qs[:, 3]
        qw = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        qx = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        qy = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        qz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
        sgn = np.where(qw < 0.0, -1.0, 1.0)
        qw = qw * sgn
        qx = qx * sgn
        qy = qy * sgn
        qz = qz * sgn
        vnorm = np.sqrt(qx * qx + qy * qy + qz * qz)
        small = vnorm < 1e-12
        scale = np.where(small, 2.0, 2.0 * np.arctan2(vnorm, qw) / np.where(small, 1.0, vnorm))
        out = np.empty((qs.shape[0], 3), dtype=np.float64)
        out[:, 0] = qx * scale
        out[:, 1] = qy * scale
        out[:, 2] = qz * scale
        return out

    def _manifold_mean(self, sigmas: np.ndarray, x_init: np.ndarray) -> np.ndarray:
        mean = x_init.copy()
        mean[0:6] = self._wm @ sigmas[:, 0:6]
        mean[10:16] = self._wm @ sigmas[:, 10:16]
        q_mean = quat_norm(x_init[6:10])
        qs = sigmas[:, 6:10]
        for _ in range(5):
            dtheta_sum = self._wm @ self._so3_log_batch(qs, q_mean)
            q_mean = quat_norm(quat_mul(q_mean, so3_exp(dtheta_sum)))
            if float(dtheta_sum[0] ** 2 + dtheta_sum[1] ** 2 + dtheta_sum[2] ** 2) < 1e-24:
                break
        mean[6:10] = q_mean
        return mean

    def _boxminus_batch(self, sigmas: np.ndarray, x_ref: np.ndarray) -> np.ndarray:
        out = np.empty((sigmas.shape[0], 15), dtype=np.float64)
        out[:, 0:6] = sigmas[:, 0:6] - x_ref[0:6]
        out[:, 6:9] = self._so3_log_batch(sigmas[:, 6:10], x_ref[6:10])
        out[:, 9:15] = sigmas[:, 10:16] - x_ref[10:16]
        return out

    def predict(self, t_s: float, dt_s: float, imu: IMUReading) -> None:
        u = np.concatenate([imu.f_meas_b, imu.omega_meas_b])
        self._last_u = u
        sigmas = self._sigma_points()
        # Propagate all 31 sigma points directly through Rumoca C99 StrapdownINS ODE
        sigmas_next = self.backend.step_rk2_batch(t_s, dt_s, sigmas, u, self.p_base)
        x_mean = self._manifold_mean(sigmas_next, sigmas_next[0])

        dx_mat = self._boxminus_batch(sigmas_next, x_mean)
        p_pred = (dx_mat.T * self._wc) @ dx_mat

        # Add discrete input/bias process noise mapped through Rumoca AD Gamma_15
        _, gam = self.backend.phi_gamma(t_s, dt_s, x_mean, u, self.p_base)
        q_d = gam @ self._q_u_for_dt(dt_s, u) @ gam.T + self._q_b_for_dt(dt_s)
        self.x = x_mean
        self.P = _ensure_psd(p_pred + q_d)

    def update_gps(self, t_s: float, gps: GPSReading) -> np.ndarray | None:
        if not gps.valid:
            return None
        z = np.concatenate([gps.r_gps_eci, gps.v_gps_eci])
        sigmas = self._sigma_points()
        # Evaluate all 31 sigma points directly through Rumoca GPS lever-arm model
        z_sigmas = self.backend.h_gps_batch(t_s, sigmas, self._last_u, self.p_base)
        z_mean = self._wm @ z_sigmas
        dz = z_sigmas - z_mean
        dx_mat = self._boxminus_batch(sigmas, self.x)

        p_zz = (dz.T * self._wc) @ dz + self.R_gps
        p_xz = (dx_mat.T * self._wc) @ dz
        k_gain = np.linalg.solve(p_zz, p_xz.T).T
        innov = z - z_mean
        self.x = boxplus(self.x, k_gain @ innov)
        self.P = _ensure_psd(self.P - k_gain @ p_zz @ k_gain.T)
        return innov


# ---------------------------------------------------------------------------
# Guidance (G): Gravity-Turn S1 + Apogee Coast Trigger + S2 PEG & GEMS
# ---------------------------------------------------------------------------


def _local_enu_basis(r_eci: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return orthonormal ``(u_r, u_e, u_n)`` radial-up, east, north unit vectors in ECI."""
    rm = float(np.linalg.norm(r_eci))
    u_r = r_eci / rm
    z_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    east = np.cross(z_hat, u_r)
    em = float(np.linalg.norm(east))
    if em < 1e-8:
        u_e = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        u_e = east / em
    u_n = np.cross(u_r, u_e)
    return u_r, u_e, u_n


def predict_kepler_apogee(r_eci: np.ndarray, v_eci: np.ndarray) -> tuple[float, float]:
    """Return ``(h_apo_m, time_to_apo_s)`` using exact two-body Keplerian relations."""
    rm = float(np.linalg.norm(r_eci))
    vm = float(np.linalg.norm(v_eci))
    eps = 0.5 * vm * vm - MU_WGS84 / rm
    if eps >= -1e-6:
        return math.inf, math.inf
    a = -MU_WGS84 / (2.0 * eps)
    h_vec = np.cross(r_eci, v_eci)
    e_vec = np.cross(v_eci, h_vec) / MU_WGS84 - r_eci / rm
    ecc = float(np.linalg.norm(e_vec))
    ra = a * (1.0 + ecc)
    h_apo = ra - RE_WGS84
    if ecc < 1e-8:
        return h_apo, 0.0
    rv = float(np.dot(r_eci, v_eci))
    # Eccentric anomaly E from (r, r.v)
    cos_e = np.clip((1.0 - rm / a) / ecc, -1.0, 1.0)
    sin_e = np.clip(rv / (ecc * math.sqrt(MU_WGS84 * a)), -1.0, 1.0)
    e_anom = math.atan2(sin_e, cos_e)
    mean_anom = e_anom - ecc * math.sin(e_anom)
    if mean_anom < 0.0:
        mean_anom += 2.0 * math.pi
    n_mean = math.sqrt(MU_WGS84 / (a * a * a))
    if mean_anom <= math.pi:
        t_to_apo = (math.pi - mean_anom) / n_mean
    else:
        t_to_apo = 0.0
    return h_apo, t_to_apo


def _s2_burn_integrals(mass_kg: float, t_go: float) -> tuple[float, float, float, float]:
    """Exact Tsiolkovsky thrust integrals ``(L, J, S, Q)`` for constant-thrust S2."""
    v_e = S2_ISP_S * G0_STD
    tau = max(mass_kg / S2_MDOT_KG_S, t_go + 1e-3)
    L = v_e * math.log(tau / (tau - t_go))
    J = L * tau - v_e * t_go
    S = -L * (tau - t_go) + v_e * t_go
    Q = S * tau - 0.5 * v_e * t_go * t_go
    return L, J, S, Q


@dataclass
class GuidanceConfig:
    target_alt_m: float = 370000.0
    vertical_rise_s: float = 2.0
    kick_end_s: float = 12.0
    kick_bias_deg: float = 19.5
    s1_hold_before_bo_s: float = 2.0
    s1_apogee_trim_gain_deg_per_km: float = 0.0
    s1_apogee_trim_max_deg: float = 3.0
    peg_freeze_tgo_s: float = 1.5
    max_gems_yaw_deg: float = 45.0
    coast_trigger_override_s: float | None = None


class AscentGuidance:
    """Closed-loop ascent guidance targeting circular equatorial LEO via TVC only."""

    def __init__(self, cfg: GuidanceConfig | None = None) -> None:
        self.cfg = GuidanceConfig() if cfg is None else cfg
        self.r_target = RE_WGS84 + self.cfg.target_alt_m
        self.v_circ_target = math.sqrt(MU_WGS84 / self.r_target)
        # Nominal S2 centroid lead time J/L ≈ 39.7 s
        L0, J0, _, _ = _s2_burn_integrals(S2_M_FULL, S2_BURN_S)
        self.nominal_dt_pre_s = J0 / L0
        self._last_u_r = 0.0
        self._last_psi = 0.0
        self._gems_sign = 1.0
        self._s2_hold_u_eci: np.ndarray | None = None
        self.rate_null_mode = False
        self.psi_gems_rad = 0.0

    def _s1_pitch_rad(
        self,
        t_s: float,
        r_cm: np.ndarray,
        v_cm: np.ndarray,
        u_r: np.ndarray,
        u_e: np.ndarray,
    ) -> float:
        cfg = self.cfg
        if t_s <= cfg.vertical_rise_s:
            return 0.5 * math.pi

        # Earth-relative velocity pitch angle (zero-AoA gravity turn reference)
        v_rel = v_cm - np.cross(np.array([0.0, 0.0, OMEGA_E]), r_cm)
        v_vert = float(np.dot(v_rel, u_r))
        v_east = max(float(np.dot(v_rel, u_e)), 1.0)
        fpa_rel = math.atan2(v_vert, v_east)

        # C1-continuous raised-cosine pitchover pulse below fpa_rel:
        # starts at 0 at vertical_rise_s, peaks at kick_bias_deg, returns smoothly to 0 at kick_end_s
        if t_s < cfg.kick_end_s:
            s = (t_s - cfg.vertical_rise_s) / max(cfg.kick_end_s - cfg.vertical_rise_s, 1e-6)
            pulse = 0.5 * (1.0 - math.cos(2.0 * math.pi * s))
            kick_offset = math.radians(cfg.kick_bias_deg) * pulse
            return float(np.clip(fpa_rel - kick_offset, math.radians(30.0), 0.5 * math.pi))

        # Gentle bounded trim on predicted coast apogee error (attenuated near high qbar)
        h_apo_pred, _ = predict_kepler_apogee(r_cm, v_cm)
        alt_m = float(np.linalg.norm(r_cm)) - RE_WGS84
        trim_weight = float(np.clip((alt_m - 12000.0) / 15000.0, 0.0, 1.0))
        if math.isfinite(h_apo_pred) and alt_m > 12000.0 and cfg.s1_apogee_trim_gain_deg_per_km > 0.0:
            err_km = (h_apo_pred - self.cfg.target_alt_m) / 1e3
            trim_deg = float(
                np.clip(
                    -cfg.s1_apogee_trim_gain_deg_per_km * err_km,
                    -cfg.s1_apogee_trim_max_deg,
                    cfg.s1_apogee_trim_max_deg,
                )
            )
            trim_rad = math.radians(trim_deg) * trim_weight
        else:
            trim_rad = 0.0
        return float(np.clip(fpa_rel + trim_rad, math.radians(30.0), 0.5 * math.pi))

    def should_stage(
        self,
        t_s: float,
        t_bo1: float,
        r_cm: np.ndarray,
        v_cm: np.ndarray,
    ) -> bool:
        coast_elapsed = t_s - t_bo1
        if coast_elapsed < 10.0:
            return False
        if self.cfg.coast_trigger_override_s is not None:
            return coast_elapsed >= self.cfg.coast_trigger_override_s
        h_apo, t_to_apo = predict_kepler_apogee(r_cm, v_cm)
        # Dynamic lead time around nominal S2 burn centroid (shifted slightly for high apogees)
        dt_pre = self.nominal_dt_pre_s
        if math.isfinite(h_apo) and h_apo < self.cfg.target_alt_m - 5000.0:
            dt_pre = min(self.nominal_dt_pre_s + 2.5, 45.0)
        if t_to_apo <= dt_pre:
            return True
        # Failsafe if vehicle is already descending past apogee
        return float(np.dot(r_cm, v_cm)) <= 0.0

    def compute(
        self,
        t_s: float,
        phase: GNCPhase,
        r_cm: np.ndarray,
        v_cm: np.ndarray,
        mass_kg: float,
        t_stage: float | None,
    ) -> np.ndarray:
        """Compute desired inertial thrust unit vector ``u_thrust_eci``."""
        u_r, u_e, u_n = _local_enu_basis(r_cm)
        self.rate_null_mode = False
        self.psi_gems_rad = 0.0

        if phase == GNCPhase.S1_BURN:
            if t_s >= S1_BURN_S - self.cfg.s1_hold_before_bo_s:
                self.rate_null_mode = True
            pitch = self._s1_pitch_rad(t_s, r_cm, v_cm, u_r, u_e)
            u_t = math.sin(pitch) * u_r + math.cos(pitch) * u_e
            return u_t / float(np.linalg.norm(u_t))

        if phase == GNCPhase.COAST or phase == GNCPhase.ORBIT:
            self._s2_hold_u_eci = None
            return u_e

        # Phase == S2_BURN: Closed-loop PEG + GEMS excess-dV yaw weave
        assert t_stage is not None
        t_elapsed = t_s - t_stage
        t_go = S2_BURN_S - t_elapsed
        if t_go <= self.cfg.peg_freeze_tgo_s:
            if self._s2_hold_u_eci is not None:
                self.psi_gems_rad = self._gems_sign * self._last_psi
                return self._s2_hold_u_eci
            t_go = max(t_go, 0.5)

        rm = float(np.linalg.norm(r_cm))
        v_r = float(np.dot(v_cm, u_r))
        v_e = float(np.dot(v_cm, u_e))
        v_n = float(np.dot(v_cm, u_n))
        v_h = math.hypot(v_e, v_n)

        # Effective radial gravity + centrifugal acceleration averaged across burn
        a_eff_now = -MU_WGS84 / (rm * rm) + (v_h * v_h) / rm
        a_eff_tgt = -MU_WGS84 / (self.r_target * self.r_target) + (self.v_circ_target * self.v_circ_target) / self.r_target
        g_bar = 0.5 * (a_eff_now + a_eff_tgt)

        L, J, S, Q = _s2_burn_integrals(mass_kg, t_go)
        dv_r = 0.0 - v_r - g_bar * t_go
        dr = self.r_target - rm - v_r * t_go - 0.5 * g_bar * t_go * t_go

        det = L * Q - J * S
        if abs(det) > 1e-6:
            A = (dv_r * Q - dr * J) / det
            u_r_cmd = float(np.clip(A, -0.85, 0.85))
        else:
            u_r_cmd = self._last_u_r
        self._last_u_r = u_r_cmd

        # GEMS: bleed excess solid-motor dV via symmetric out-of-plane yaw weave
        horiz_scale = math.sqrt(max(1.0 - u_r_cmd * u_r_cmd, 0.05))
        dv_rem_horiz = L * horiz_scale
        dv_req = max(self.v_circ_target - v_e, 0.0)
        if dv_rem_horiz > dv_req + 1.0:
            cos_psi = float(np.clip(dv_req / dv_rem_horiz, math.cos(math.radians(self.cfg.max_gems_yaw_deg)), 1.0))
            psi_mag = math.acos(cos_psi)
        else:
            psi_mag = 0.0

        # Flip weave sign smoothly so cross-track velocity & inclination cancel to ~0 deg
        if psi_mag > 1e-4:
            if t_go < 0.65 * S2_BURN_S and self._gems_sign * v_n > 5.0:
                self._gems_sign = -self._gems_sign
        else:
            self._gems_sign = 1.0
        self._last_psi = psi_mag
        psi_cmd = self._gems_sign * psi_mag
        self.psi_gems_rad = psi_cmd

        u_h = math.cos(psi_cmd) * u_e + math.sin(psi_cmd) * u_n
        u_t = u_r_cmd * u_r + horiz_scale * u_h
        u_t /= float(np.linalg.norm(u_t))
        if t_go <= self.cfg.peg_freeze_tgo_s + 0.15:
            self._s2_hold_u_eci = u_t.copy()
        return u_t


# ---------------------------------------------------------------------------
# Attitude Control (C): Gain-Scheduled 2-Axis TVC Pointing Controller
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TVCControlGains:
    kp_rad_s: float = 1.8
    kd_rad_s: float = 5.0
    max_slew_deg_s: float = 50.0
    max_gimbal_deg: float = 15.0


class TVCAttitudeController:
    """Moment-normalized cascaded 2-axis TVC pointing controller."""

    def __init__(self, gains: TVCControlGains | None = None) -> None:
        self.gains = TVCControlGains() if gains is None else gains

    def compute(
        self,
        q_hat: np.ndarray,
        omega_hat_b: np.ndarray,
        u_thrust_eci: np.ndarray,
        mass_kg: float,
        staged: bool,
        thrust_n: float,
        rate_null_only: bool = False,
    ) -> np.ndarray:
        if thrust_n <= 0.0:
            return np.zeros(2, dtype=np.float64)

        g = self.gains
        if rate_null_only:
            omega_cmd = np.zeros(2, dtype=np.float64)
        else:
            c_ib = quat_to_dcm(q_hat)
            u_b = c_ib.T @ u_thrust_eci
            # Shortest-path 2-axis pitch/yaw pointing error (ignores unactuated roll)
            # +delta_y -> +M_y -> +omega_y (nose toward -Z_b); +delta_z -> +M_z -> +omega_z (nose toward +Y_b)
            e_y = math.atan2(-float(u_b[2]), float(u_b[0]))
            e_z = math.atan2(float(u_b[1]), float(u_b[0]))
            w_max = math.radians(g.max_slew_deg_s)
            omega_cmd = np.array(
                [
                    float(np.clip(g.kp_rad_s * e_y, -w_max, w_max)),
                    float(np.clip(g.kp_rad_s * e_z, -w_max, w_max)),
                ],
                dtype=np.float64,
            )

        w_err = omega_cmd - omega_hat_b[1:3]
        i_yy = inertia_yy_kgm2(mass_kg, staged)
        l_tvc = nozzle_lever_arm_m(mass_kg, staged)
        tau_cmd = i_yy * g.kd_rad_s * w_err
        delta = tau_cmd / max(thrust_n * l_tvc, 1.0)
        lim = math.radians(g.max_gimbal_deg)
        mag = float(np.linalg.norm(delta))
        if mag > lim and mag > 0.0:
            delta *= lim / mag
        return delta


# ---------------------------------------------------------------------------
# Integrated Flight-Software GNC Controller
# ---------------------------------------------------------------------------


class AscentGNCController:
    """Integrated G + N + C flight computer consuming only IMU and GPS readings."""

    def __init__(
        self,
        x0_imu: np.ndarray,
        *,
        nav_filter: NavFilterKind = "mekf",
        imu_spec: IMUSpec = LN200S_SPEC,
        gps_spec: GPSSpec = TR2S_LEO_LV_SPEC,
        guidance_cfg: GuidanceConfig | None = None,
        control_gains: TVCControlGains | None = None,
        backend: RumocaINSBackend | None = None,
        dt_imu_s: float = 0.005,
        ctrl_rate_hz: float = 100.0,
        guid_rate_hz: float = 10.0,
        p0_cov: np.ndarray | None = None,
    ) -> None:
        if nav_filter not in ("mekf", "ukf"):
            raise ValueError(f"nav_filter must be 'mekf' or 'ukf', got {nav_filter!r}")
        self.nav_filter_name: NavFilterKind = nav_filter
        self.imu_spec = imu_spec
        self.gps_spec = gps_spec
        self.backend = RumocaINSBackend() if backend is None else backend

        if nav_filter == "mekf":
            self.nav: _BaseINSFilter = ErrorStateMEKF(
                self.backend, x0_imu, imu_spec, gps_spec, dt_nom_s=dt_imu_s, P0=p0_cov
            )
        else:
            self.nav = ManifoldUKF(
                self.backend, x0_imu, imu_spec, gps_spec, dt_nom_s=dt_imu_s, P0=p0_cov
            )

        self.guidance = AscentGuidance(guidance_cfg)
        self.control = TVCAttitudeController(control_gains)

        self.phase: GNCPhase = GNCPhase.S1_BURN
        self.t_bo1: float | None = None
        self.t_stage: float | None = None
        self.t_bo2: float | None = None
        self._m_hat = S1_M_FULL
        self._burnout_timer = 0.0

        self._ctrl_period = 1.0 / ctrl_rate_hz
        self._guid_period = 1.0 / guid_rate_hz
        self._last_ctrl_t = -1e9
        self._last_guid_t = -1e9
        self._u_t_cmd = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self._delta_cmd = np.zeros(2, dtype=np.float64)
        self._last_t: float | None = None

    @property
    def staged(self) -> bool:
        return self.phase in (GNCPhase.S2_BURN, GNCPhase.ORBIT)

    def _update_phase_and_mass(self, t_s: float, dt_s: float, imu: IMUReading) -> None:
        f_x_corr = float(imu.f_meas_b[0] - self.nav.x[13])
        if self.phase == GNCPhase.S1_BURN:
            self._m_hat = max(S1_M_FULL - S1_MDOT_KG_S * t_s, 134000.0)
            if t_s > 5.0 and f_x_corr < G0_STD:
                self._burnout_timer += dt_s
                if self._burnout_timer >= 0.05:
                    self.t_bo1 = t_s
                    self._burnout_timer = 0.0
                    self.phase = GNCPhase.COAST
            else:
                self._burnout_timer = 0.0
        elif self.phase == GNCPhase.COAST:
            assert self.t_bo1 is not None
            r_cm, v_cm, _, _ = self.nav.cm_state(self._m_hat, staged=False, omega_meas_b=imu.omega_meas_b)
            if self.guidance.should_stage(t_s, self.t_bo1, r_cm, v_cm):
                self.t_stage = t_s
                self._m_hat = S2_M_FULL
                self._burnout_timer = 0.0
                self.phase = GNCPhase.S2_BURN
                self._last_guid_t = -1e9
                self._last_ctrl_t = -1e9
        elif self.phase == GNCPhase.S2_BURN:
            assert self.t_stage is not None
            self._m_hat = max(S2_M_FULL - S2_MDOT_KG_S * (t_s - self.t_stage), S2_M_EMPTY)
            if (t_s - self.t_stage) > 5.0 and f_x_corr < G0_STD:
                self._burnout_timer += dt_s
                if self._burnout_timer >= 0.05:
                    self.t_bo2 = t_s
                    self._burnout_timer = 0.0
                    self.phase = GNCPhase.ORBIT
            else:
                self._burnout_timer = 0.0

    def step(
        self,
        t_s: float,
        imu: IMUReading,
        gps: GPSReading | None = None,
    ) -> TVCCommand:
        """Advance N (200 Hz / 5 Hz), G (10 Hz), and C (100 Hz) from sensor readings only."""
        dt_s = 0.0 if self._last_t is None else max(0.0, t_s - self._last_t)
        self._last_t = t_s

        # Navigation (N)
        if dt_s > 0.0:
            self.nav.predict(t_s - dt_s, dt_s, imu)
        if gps is not None and gps.valid:
            self.nav.update_gps(t_s, gps)

        # Phase / solid-burnout / staging logic (sensor-driven)
        self._update_phase_and_mass(t_s, dt_s, imu)
        staged = self.staged
        r_cm, v_cm, q_hat, omega_hat = self.nav.cm_state(self._m_hat, staged=staged, omega_meas_b=imu.omega_meas_b)

        # Guidance (G) at 10 Hz
        if (t_s - self._last_guid_t) >= self._guid_period - 1e-9:
            self._last_guid_t = t_s
            self._u_t_cmd = self.guidance.compute(t_s, self.phase, r_cm, v_cm, self._m_hat, self.t_stage)

        # Attitude Control (C) at 100 Hz
        if (t_s - self._last_ctrl_t) >= self._ctrl_period - 1e-9:
            self._last_ctrl_t = t_s
            if self.phase == GNCPhase.S1_BURN:
                thrust_n = S1_THRUST_N
            elif self.phase == GNCPhase.S2_BURN:
                thrust_n = S2_THRUST_N
            else:
                thrust_n = 0.0
            self._delta_cmd = self.control.compute(
                q_hat,
                omega_hat,
                self._u_t_cmd,
                self._m_hat,
                staged=staged,
                thrust_n=thrust_n,
                rate_null_only=self.guidance.rate_null_mode,
            )

        s1_cmd = 1.0 if self.phase == GNCPhase.S1_BURN else 0.0
        s2_cmd = 1.0 if self.phase == GNCPhase.S2_BURN else 0.0
        staged_cmd = 1.0 if staged else 0.0
        return TVCCommand(
            stage1_cmd=s1_cmd,
            stage2_cmd=s2_cmd,
            staged_cmd=staged_cmd,
            delta_cmd_rad=self._delta_cmd.copy(),
            phase=self.phase,
            u_thrust_eci=self._u_t_cmd.copy(),
            psi_gems_rad=self.guidance.psi_gems_rad,
        )


def initial_imu_state_from_cm(
    r_cm0: np.ndarray,
    v_cm0: np.ndarray,
    q_ib0: np.ndarray,
    omega_b0: np.ndarray,
    mass_kg: float = S1_M_FULL,
    imu_pos_vrs_m: tuple[float, float, float] = DEFAULT_IMU_POS_VRS_M,
) -> np.ndarray:
    """Compute exact 16-state initial IMU-origin filter state from launch-pad CM state."""
    c_ib = quat_to_dcm(q_ib0)
    r_imu_b = sensor_lever_arm_b(imu_pos_vrs_m, mass_kg, staged=False)
    r_imu0 = r_cm0 + c_ib @ r_imu_b
    v_imu0 = v_cm0 + c_ib @ np.cross(omega_b0, r_imu_b)
    return np.concatenate([r_imu0, v_imu0, quat_norm(q_ib0), np.zeros(6, dtype=np.float64)])


__all__ = [
    "DEFAULT_GPS_POS_VRS_M",
    "DEFAULT_IMU_POS_VRS_M",
    "AscentGNCController",
    "AscentGuidance",
    "ErrorStateMEKF",
    "GNCPhase",
    "GuidanceConfig",
    "ManifoldUKF",
    "NavFilterKind",
    "RumocaINSBackend",
    "TVCAttitudeController",
    "TVCCommand",
    "TVCControlGains",
    "boxminus",
    "boxplus",
    "initial_imu_state_from_cm",
    "predict_kepler_apogee",
]
