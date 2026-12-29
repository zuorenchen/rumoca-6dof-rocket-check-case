"""Run 6-DoF ECI/WGS-84/J2 ascent simulations from RocketPy objects using Rumoca's C plant."""

from __future__ import annotations

import math
import time
from bisect import bisect_right
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from c_plant_wrapper import CPlant
from scipy.integrate import solve_ivp

from ._common import (
    E2,
    OMEGA_E,
    RE_WGS84,
    WGS84_B,
    WGS84_EP2,
    dcm_to_quat,
    lla_to_ecef,
    ned_to_eci_dcm,
)
from .c_runner import extract_airbrakes_grid
from .extractor import (
    EXT_WRENCH_SLOT_NAMES,
    RocketPyExtractedParams,
    extract_rocketpy_params,
)

# Coordinate frame transforms:
# B_rp (+z_rp nose, +x_rp, +y_rp) -> B_aero (+x_b nose, +y_b, +z_b)
P_RP_TO_AERO = np.array(
    [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
    dtype=np.float64,
)
# ENU -> NED
T_NED_ENU = np.array(
    [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]],
    dtype=np.float64,
)

# Match RocketPy `Flight` default LSODA absolute tolerances:
# position/velocity 1e-3, quaternion 1e-6, angular rates 1e-3.
ROCKETPY_DEFAULT_ATOL = np.array([1.0e-3] * 6 + [1.0e-6] * 4 + [1.0e-3] * 3, dtype=np.float64)

_OMEGA_E_VEC = np.array([0.0, 0.0, OMEGA_E], dtype=np.float64)

ExtraAeroFn = Callable[[float, dict[str, Any]], tuple[np.ndarray, np.ndarray]]


def euler313_to_dcm(phi_rad: float, theta_rad: float, psi_rad: float) -> np.ndarray:
    """Return ENU <- B_rp DCM for RocketPy's intrinsic 3-1-3 (psi, theta, phi) convention.

    Matches `Matrix.transformation(euler313_to_quaternions(phi, theta, psi))` in RocketPy.
    """
    c_psi, s_psi = math.cos(psi_rad), math.sin(psi_rad)
    c_th, s_th = math.cos(theta_rad), math.sin(theta_rad)
    c_phi, s_phi = math.cos(phi_rad), math.sin(phi_rad)
    rz_psi = np.array([[c_psi, -s_psi, 0.0], [s_psi, c_psi, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rx_th = np.array([[1.0, 0.0, 0.0], [0.0, c_th, -s_th], [0.0, s_th, c_th]], dtype=np.float64)
    rz_phi = np.array([[c_phi, -s_phi, 0.0], [s_phi, c_phi, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz_psi @ rx_th @ rz_phi


def launch_attitude_c_nb(inclination_deg: float, heading_deg: float, rail_button_phi_rad: float = 0.0) -> np.ndarray:
    """Return C_nb (B_aero -> NED) for RocketPy launch `(inclination, heading)`."""
    psi = math.radians(-heading_deg)
    theta = math.radians(inclination_deg - 90.0)
    K_enu_rp = euler313_to_dcm(rail_button_phi_rad, theta, psi)
    return T_NED_ENU @ K_enu_rp @ P_RP_TO_AERO


def quat_to_dcm(q: np.ndarray) -> np.ndarray:
    """Return DCM from scalar-first unit quaternion `[w, x, y, z]`."""
    qn = q / np.linalg.norm(q)
    w, x, y, z = qn
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _eval_v_up_fast(t: float, x: np.ndarray, spherical_earth: bool = False) -> float:
    """Analytical Bowring ECI->geodetic vertical velocity `v_up = -v_d` matching C99 runner."""
    rx, ry, rz = float(x[0]), float(x[1]), float(x[2])
    vx, vy, vz = float(x[3]), float(x[4]), float(x[5])
    th = OMEGA_E * t
    c, s = math.cos(th), math.sin(th)
    xe = c * rx + s * ry
    ye = -s * rx + c * ry
    ze = rz
    p = math.hypot(xe, ye)
    lon = math.atan2(ye, xe)
    if spherical_earth:
        lat = math.atan2(ze, p)
    else:
        psi = math.atan2(ze * RE_WGS84, p * WGS84_B)
        sp, cp = math.sin(psi), math.cos(psi)
        lat = math.atan2(
            ze + WGS84_EP2 * WGS84_B * sp * sp * sp,
            p - E2 * RE_WGS84 * cp * cp * cp,
        )
    lam = lon + th
    clat, slat = math.cos(lat), math.sin(lat)
    clam, slam = math.cos(lam), math.sin(lam)
    vrx = vx + OMEGA_E * ry
    vry = vy - OMEGA_E * rx
    vrz = vz
    return clat * clam * vrx + clat * slam * vry + slat * vrz


class _FastAirBrakeTable:
    """Pre-sampled schedule and 2D bilinear Cd table built via `extract_airbrakes_grid`."""

    def __init__(
        self,
        ab: Any,
        schedule: Callable[[float], float],
        coast_knots: Sequence[float],
        max_time: float,
    ) -> None:
        _, ab_override, ab_area, sched_t, sched_u, t_on, t_off, d_grid, m_grid, cd_flat = extract_airbrakes_grid(
            [ab], schedule, coast_knots=coast_knots, max_time=max_time
        )
        self.override_rocket_drag = bool(ab_override)
        self.ref_area = float(ab_area)
        self.t_on = float(t_on)
        self.t_off = float(t_off)
        self.sched_u = np.ascontiguousarray(sched_u, dtype=np.float64)
        self.n_sched = int(self.sched_u.size)
        self.st0 = float(sched_t[0]) if self.n_sched > 0 else 0.0
        dt_span = float(sched_t[-1] - sched_t[0]) if self.n_sched >= 2 else 0.0
        self.inv_dt = (self.n_sched - 1) / dt_span if dt_span > 0.0 else 0.0

        self.d_grid = [float(v) for v in d_grid]
        self.m_grid = [float(v) for v in m_grid]
        nd, nm = len(self.d_grid), len(self.m_grid)
        self.nd = nd
        self.nm = nm
        self.cd_2d = np.ascontiguousarray(cd_flat.reshape((nd, nm)), dtype=np.float64)

        self.d0 = self.d_grid[0]
        self.d1 = self.d_grid[-1]
        self.m0 = self.m_grid[0]
        self.m1 = self.m_grid[-1]
        self.d_uniform = bool(nd >= 2 and np.allclose(np.diff(d_grid), d_grid[1] - d_grid[0], rtol=1.0e-9, atol=1.0e-12))
        self.m_uniform = bool(nm >= 2 and np.allclose(np.diff(m_grid), m_grid[1] - m_grid[0], rtol=1.0e-9, atol=1.0e-12))
        self.inv_dd = (nd - 1) / (self.d1 - self.d0) if (self.d_uniform and self.d1 > self.d0) else 0.0
        self.inv_dm = (nm - 1) / (self.m1 - self.m0) if (self.m_uniform and self.m1 > self.m0) else 0.0

    def eval_deploy(self, t: float) -> float:
        if t < self.t_on or t >= self.t_off or self.n_sched == 0:
            return 0.0
        if self.n_sched == 1 or self.inv_dt == 0.0:
            return float(self.sched_u[0])
        u = (t - self.st0) * self.inv_dt
        if u <= 0.0:
            return float(self.sched_u[0])
        k = int(u)
        if k >= self.n_sched - 1:
            return float(self.sched_u[-1])
        frac = u - k
        u0 = float(self.sched_u[k])
        return u0 + frac * (float(self.sched_u[k + 1]) - u0)

    def eval_cd(self, deploy: float, mach: float) -> float:
        if deploy <= self.d0:
            i0, td = 0, 0.0
        elif deploy >= self.d1:
            i0, td = max(0, self.nd - 2), 1.0 if self.nd >= 2 else 0.0
        elif self.d_uniform and self.inv_dd > 0.0:
            fd = (deploy - self.d0) * self.inv_dd
            i0 = min(int(fd), self.nd - 2)
            td = fd - i0
        else:
            i0 = max(0, min(bisect_right(self.d_grid, deploy) - 1, self.nd - 2))
            denom = self.d_grid[i0 + 1] - self.d_grid[i0]
            td = (deploy - self.d_grid[i0]) / denom if denom > 0.0 else 0.0

        if mach <= self.m0:
            j0, tm = 0, 0.0
        elif mach >= self.m1:
            j0, tm = max(0, self.nm - 2), 1.0 if self.nm >= 2 else 0.0
        elif self.m_uniform and self.inv_dm > 0.0:
            fm = (mach - self.m0) * self.inv_dm
            j0 = min(int(fm), self.nm - 2)
            tm = fm - j0
        else:
            j0 = max(0, min(bisect_right(self.m_grid, mach) - 1, self.nm - 2))
            denom = self.m_grid[j0 + 1] - self.m_grid[j0]
            tm = (mach - self.m_grid[j0]) / denom if denom > 0.0 else 0.0

        if self.nd == 1 and self.nm == 1:
            return float(self.cd_2d[0, 0])
        if self.nd == 1:
            return float((1.0 - tm) * self.cd_2d[0, j0] + tm * self.cd_2d[0, j0 + 1])
        if self.nm == 1:
            return float((1.0 - td) * self.cd_2d[i0, 0] + td * self.cd_2d[i0 + 1, 0])

        c00 = float(self.cd_2d[i0, j0])
        c01 = float(self.cd_2d[i0, j0 + 1])
        c10 = float(self.cd_2d[i0 + 1, j0])
        c11 = float(self.cd_2d[i0 + 1, j0 + 1])
        return (1.0 - td) * ((1.0 - tm) * c00 + tm * c01) + td * ((1.0 - tm) * c10 + tm * c11)

    def axial_force(
        self,
        deploy: float,
        mach: float,
        rho: float,
        tas: float,
        vx_rel: float,
        f_drag_nat: float,
    ) -> float:
        """Return additive `F_aero_ext_bx` [N] for this airbrake at `(deploy, mach)`."""
        f_ab_x = -0.5 * rho * tas * vx_rel * self.ref_area * self.eval_cd(deploy, mach)
        return (f_ab_x - f_drag_nat) if self.override_rocket_drag else f_ab_x


class RumocaAscentFlight:
    """Replace RocketPy's free-flight ascent solver with Rumoca's 6-DoF ECI/WGS-84/J2 plant."""

    def __init__(
        self,
        rocket: Any,
        environment: Any,
        rail_length: float,
        inclination: float = 90.0,
        heading: float = 0.0,
        max_time: float = 60.0,
        max_time_step: float = np.inf,
        rtol: float = 1.0e-6,
        atol: float | Sequence[float] | np.ndarray | None = None,
        ode_solver: str = "LSODA",
        mach_max: float = 2.0,
        extra_aero_fn: ExtraAeroFn | None = None,
        air_brakes_schedule: Callable[[float], float] | None = None,
        coast_knots: Sequence[float] = (),
        use_spherical_earth: bool = False,
        gravity_j2_scale: float = 1.0,
        plant: CPlant | None = None,
        extracted: RocketPyExtractedParams | None = None,
    ) -> None:
        self.rocket = rocket
        self.environment = environment
        self.rail_length = float(rail_length)
        self.inclination = float(inclination)
        self.heading = float(heading)
        self.ode_solver = str(ode_solver)
        self.extra_aero_fn = extra_aero_fn
        self.air_brakes_schedule = air_brakes_schedule
        self.coast_knots = tuple(sorted({float(tk) for tk in coast_knots}))
        self.use_spherical_earth = bool(use_spherical_earth)

        if extracted is None:
            self.extracted: RocketPyExtractedParams = extract_rocketpy_params(
                rocket,
                environment,
                rail_length=self.rail_length,
                mach_max=mach_max,
                use_spherical_earth=self.use_spherical_earth,
                gravity_j2_scale=gravity_j2_scale,
            )
        else:
            self.extracted = extracted
        self.plant = CPlant.from_build("rocketpy") if plant is None else plant

        # Cache slot indices for fast inner-loop access
        self._p_motor_on = self.plant.p_slot("motor_on")
        self._p_ext_slots = tuple(self.plant.p_slot(name) for name in EXT_WRENCH_SLOT_NAMES)
        self._y_alt = self.plant.y_slot("alt_m")
        self._y_lat = self.plant.y_slot("lat_deg")
        self._y_lon = self.plant.y_slot("lon_deg")
        i_v_ned = self.plant.y_slot("v_ned")
        self._y_v_ned = (i_v_ned, i_v_ned + 1, i_v_ned + 2)
        self._y_rho = self.plant.y_slot("rho_kg_m3")
        self._y_tas = self.plant.y_slot("tas_m_s")
        self._y_mach = self.plant.y_slot("mach")
        self._y_alpha = self.plant.y_slot("alpha_deg")
        i_v_rel_b = self.plant.y_slot("v_rel_b_out")
        self._y_v_rel_b = (i_v_rel_b, i_v_rel_b + 1, i_v_rel_b + 2)
        self._y_F_thrust = self.plant.y_slot("F_thrust_x")
        self._y_F_drag_nat = self.plant.y_slot("F_drag_nat_x")
        i_F_aero = self.plant.y_slot("F_aero_b")
        self._y_F_aero = (i_F_aero, i_F_aero + 1, i_F_aero + 2)
        i_M_aero = self.plant.y_slot("M_aero_cm_b")
        self._y_M_aero = (i_M_aero, i_M_aero + 1, i_M_aero + 2)
        self._y_mass = self.plant.y_slot("mass_kg")
        self._y_xcm = self.plant.y_slot("x_cm_wrt_cdm")
        i_g_eci = self.plant.y_slot("g_eci")
        self._y_g_eci = (i_g_eci, i_g_eci + 1, i_g_eci + 2)

        self._p_base = np.ascontiguousarray(self.plant.make_params(self.extracted.params), dtype=np.float64)
        self._fast_airbrakes: list[_FastAirBrakeTable] = []
        if self.air_brakes_schedule is not None and self.extracted.air_brakes:
            self._fast_airbrakes = [
                _FastAirBrakeTable(ab, self.air_brakes_schedule, self.coast_knots, max_time)
                for ab in self.extracted.air_brakes
            ]
        self._has_ext_aero = (self.extra_aero_fn is not None) or bool(self._fast_airbrakes)

        if atol is None:
            atol_val: float | np.ndarray = ROCKETPY_DEFAULT_ATOL.copy()
        elif np.ndim(atol) == 0:
            atol_val = float(atol)
        else:
            atol_val = np.asarray(atol, dtype=np.float64)

        self.nfev = 0
        self.rail_time_s = 0.0
        self.solve_time_s = 0.0
        self.telemetry_time_s = 0.0
        self._run(
            max_time=max_time,
            max_time_step=max_time_step,
            rtol=rtol,
            atol=atol_val,
            ode_solver=self.ode_solver,
        )
        ascent_dur = max(0.0, self.apogee_time - self.out_of_rail_time)
        self.rtf = (ascent_dur / self.solve_time_s) if self.solve_time_s > 0.0 else math.inf

    def _compute_ext_wrench(
        self,
        t: float,
        x: np.ndarray,
        p_work: np.ndarray,
        p_ptr: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate external aero force/moment (AirBrakes + custom callback) in aerospace body frame."""
        F_ext = np.zeros(3, dtype=np.float64)
        M_ext = np.zeros(3, dtype=np.float64)

        active_ab = [(ab, ab.eval_deploy(t)) for ab in self._fast_airbrakes]
        active_ab = [(ab, dep) for ab, dep in active_ab if dep > 0.0]
        if not active_ab and self.extra_aero_fn is None:
            return F_ext, M_ext

        for slot in self._p_ext_slots:
            p_work[slot] = 0.0
        y0 = self.plant.refresh_ptr(t, x, p_ptr)
        rho = float(y0[self._y_rho])
        tas = float(y0[self._y_tas])
        mach = float(y0[self._y_mach])
        v_rel_bx = float(y0[self._y_v_rel_b[0]])
        F_drag_nat_x = float(y0[self._y_F_drag_nat])
        if self.extra_aero_fn is not None:
            alt_m = float(y0[self._y_alt])
            alpha_deg = float(y0[self._y_alpha])
            mass_kg = float(y0[self._y_mass])
            v_rel_b = np.array([y0[i] for i in self._y_v_rel_b], dtype=np.float64)

        for ab, dep in active_ab:
            F_ext[0] += ab.axial_force(dep, mach, rho, tas, v_rel_bx, F_drag_nat_x)

        if self.extra_aero_fn is not None:
            obs = {
                "alt_m": alt_m,
                "alt_agl": alt_m - self.extracted.elevation_m,
                "rho": rho,
                "tas": tas,
                "mach": mach,
                "alpha_deg": alpha_deg,
                "v_rel_b": v_rel_b,
                "F_drag_nat_x": F_drag_nat_x,
                "mass_kg": mass_kg,
            }
            df, dm = self.extra_aero_fn(t, obs)
            F_ext += np.asarray(df, dtype=np.float64)
            M_ext += np.asarray(dm, dtype=np.float64)

        return F_ext, M_ext

    def _make_free_flight_rhs(
        self,
        motor_flag: float,
        allow_ab: bool,
        p_work: np.ndarray,
        p_ptr: Any,
    ) -> Callable[[float, np.ndarray], np.ndarray]:
        """Build a specialized low-overhead RHS callback for `solve_ivp`."""
        s_motor = self._p_motor_on
        s_fx = self._p_ext_slots[0]
        ext_slots = self._p_ext_slots
        y_rho = self._y_rho
        y_tas = self._y_tas
        y_mach = self._y_mach
        y_vrel_x = self._y_v_rel_b[0]
        y_fdrag = self._y_F_drag_nat
        rhs_ptr = self.plant.rhs_ptr
        refresh_ptr = self.plant.refresh_ptr
        fast_abs = self._fast_airbrakes

        if self.extra_aero_fn is not None:
            def rhs_custom(ts: float, xs: np.ndarray) -> np.ndarray:
                p_work[s_motor] = motor_flag
                F_ext, M_ext = self._compute_ext_wrench(ts, xs, p_work, p_ptr)
                for idx, slot in enumerate(ext_slots[:3]):
                    p_work[slot] = F_ext[idx]
                for idx, slot in enumerate(ext_slots[3:]):
                    p_work[slot] = M_ext[idx]
                return rhs_ptr(ts, xs, p_ptr)
            return rhs_custom

        if allow_ab and fast_abs:
            if len(fast_abs) == 1:
                ab0 = fast_abs[0]
                ab0_t_on, ab0_t_off = ab0.t_on, ab0.t_off
                ab0_dep, ab0_force = ab0.eval_deploy, ab0.axial_force

                def rhs_ab1(ts: float, xs: np.ndarray) -> np.ndarray:
                    p_work[s_motor] = motor_flag
                    if ab0_t_on <= ts < ab0_t_off:
                        dep = ab0_dep(ts)
                        if dep > 0.0:
                            p_work[s_fx] = 0.0
                            y0 = refresh_ptr(ts, xs, p_ptr)
                            p_work[s_fx] = ab0_force(
                                dep,
                                float(y0[y_mach]),
                                float(y0[y_rho]),
                                float(y0[y_tas]),
                                float(y0[y_vrel_x]),
                                float(y0[y_fdrag]),
                            )
                        else:
                            p_work[s_fx] = 0.0
                    else:
                        p_work[s_fx] = 0.0
                    return rhs_ptr(ts, xs, p_ptr)
                return rhs_ab1

            def rhs_ab_multi(ts: float, xs: np.ndarray) -> np.ndarray:
                p_work[s_motor] = motor_flag
                active = [(ab, ab.eval_deploy(ts)) for ab in fast_abs]
                active = [(ab, dep) for ab, dep in active if dep > 0.0]
                if active:
                    p_work[s_fx] = 0.0
                    y0 = refresh_ptr(ts, xs, p_ptr)
                    rho = float(y0[y_rho])
                    tas = float(y0[y_tas])
                    mach = float(y0[y_mach])
                    vx_rel = float(y0[y_vrel_x])
                    f_drag_nat = float(y0[y_fdrag])
                    p_work[s_fx] = sum(ab.axial_force(dep, mach, rho, tas, vx_rel, f_drag_nat) for ab, dep in active)
                else:
                    p_work[s_fx] = 0.0
                return rhs_ptr(ts, xs, p_ptr)
            return rhs_ab_multi

        def rhs_clean(ts: float, xs: np.ndarray) -> np.ndarray:
            p_work[s_motor] = motor_flag
            return rhs_ptr(ts, xs, p_ptr)
        return rhs_clean

    def _rail_state_from_sv(
        self,
        t: float,
        s: float,
        v_s: float,
        r_pad: np.ndarray,
        C_in0: np.ndarray,
        C_nb0: np.ndarray,
    ) -> np.ndarray:
        u_nose_ned = C_nb0[:, 0]
        r_eci = r_pad + C_in0 @ (u_nose_ned * s)
        # Rotate pad attitude slightly with Earth over t so body remains aligned with local rail
        ang = OMEGA_E * t
        c, sn = math.cos(ang), math.sin(ang)
        Rz = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        r_eci = Rz @ r_eci
        C_in = Rz @ C_in0
        v_rel_eci = C_in @ (u_nose_ned * v_s)
        v_eci = v_rel_eci + np.cross(_OMEGA_E_VEC, r_eci)
        C_ib = C_in @ C_nb0
        q_ib = dcm_to_quat(C_ib)
        omega_b = C_ib.T @ _OMEGA_E_VEC
        return np.concatenate([r_eci, v_eci, q_ib, omega_b])

    def _run_rail_phase(
        self,
        r_pad: np.ndarray,
        C_in0: np.ndarray,
        C_nb0: np.ndarray,
        burn_end_s: float,
    ) -> tuple[list[float], list[np.ndarray], list[float], list[float], np.ndarray]:
        """Lightweight 1-D kinematic rail departure (no rail-button or tip-off forces)."""
        eff_rl = self.extracted.effective_1rl_m
        p_rail = np.ascontiguousarray(self._p_base, dtype=np.float64)
        p_rail[self._p_motor_on] = 1.0
        for slot in self._p_ext_slots:
            p_rail[slot] = 0.0
        p_rail_ptr = self.plant.dptr(p_rail)

        def rail_accel(t_cur: float, s_cur: float, v_cur: float) -> float:
            p_rail[self._p_motor_on] = 1.0 if t_cur < burn_end_s else 0.0
            x_cur = self._rail_state_from_sv(t_cur, s_cur, v_cur, r_pad, C_in0, C_nb0)
            y_cur = self.plant.refresh_ptr(t_cur, x_cur, p_rail_ptr)
            m_cur = max(float(y_cur[self._y_mass]), 1.0e-6)
            F_t = float(y_cur[self._y_F_thrust])
            F_d = float(y_cur[self._y_F_drag_nat])
            g_eci = np.array([y_cur[i] for i in self._y_g_eci], dtype=np.float64)
            C_ib = quat_to_dcm(x_cur[6:10])
            g_axial = -float(np.dot(g_eci, C_ib[:, 0]))
            a_raw = (F_t + F_d) / m_cur - g_axial
            if v_cur <= 0.0 and a_raw <= 0.0:
                return 0.0
            return a_raw

        x_init = self._rail_state_from_sv(0.0, 0.0, 0.0, r_pad, C_in0, C_nb0)
        t_list: list[float] = [0.0]
        x_list: list[np.ndarray] = [x_init]
        motor_list: list[float] = [1.0]
        a_rail_list: list[float] = [rail_accel(0.0, 0.0, 0.0)]

        if eff_rl <= 0.0:
            return t_list, x_list, motor_list, a_rail_list, x_list[-1]

        t_cur = 0.0
        s_cur = 0.0
        v_cur = 0.0
        dt = 0.002
        t_limit = max(burn_end_s, 10.0)
        sample_stride = 5  # save every 0.01 s during rail slide
        step = 0

        while s_cur < eff_rl and t_cur < t_limit:
            h = min(dt, t_limit - t_cur)
            v1 = v_cur
            a1 = rail_accel(t_cur, s_cur, v1)
            v2 = max(0.0, v_cur + 0.5 * h * a1)
            a2 = rail_accel(t_cur + 0.5 * h, s_cur + 0.5 * h * v1, v2)
            v3 = max(0.0, v_cur + 0.5 * h * a2)
            a3 = rail_accel(t_cur + 0.5 * h, s_cur + 0.5 * h * v2, v3)
            v4 = max(0.0, v_cur + h * a3)
            a4 = rail_accel(t_cur + h, s_cur + h * v3, v4)

            v_next = max(0.0, v_cur + (h / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4))
            s_next = s_cur + (h / 6.0) * (v1 + 2.0 * v2 + 2.0 * v3 + v4)
            if s_next >= eff_rl and s_next > s_cur:
                frac = (eff_rl - s_cur) / (s_next - s_cur)
                t_cur += frac * h
                v_cur += frac * (v_next - v_cur)
                s_cur = eff_rl
                break
            t_cur += h
            s_cur = s_next
            v_cur = v_next
            step += 1
            if step % sample_stride == 0:
                t_list.append(t_cur)
                x_list.append(self._rail_state_from_sv(t_cur, s_cur, v_cur, r_pad, C_in0, C_nb0))
                motor_list.append(1.0 if t_cur < burn_end_s else 0.0)
                a_rail_list.append(rail_accel(t_cur, s_cur, v_cur))

        x_exit = self._rail_state_from_sv(t_cur, s_cur, v_cur, r_pad, C_in0, C_nb0)
        if t_cur > t_list[-1] + 1.0e-9:
            t_list.append(t_cur)
            x_list.append(x_exit)
            motor_list.append(1.0 if t_cur < burn_end_s else 0.0)
            a_rail_list.append(rail_accel(t_cur, s_cur, v_cur))
        self.out_of_rail_time = float(t_cur)
        self.out_of_rail_velocity = float(v_cur)
        return t_list, x_list, motor_list, a_rail_list, x_exit

    def _populate_telemetry(
        self,
        all_t: list[float],
        all_x: list[np.ndarray],
        all_m: list[float],
        a_rail_list: list[float],
        n_rail_strict: int,
        u_nose_up: float,
        reached_apogee: bool,
    ) -> None:
        """Evaluate full telemetry channels across the saved trajectory mesh (outside timed solve)."""
        t_tel0 = time.perf_counter()
        n = len(all_t)
        self.t = np.asarray(all_t, dtype=np.float64)
        self.x = np.vstack(all_x)
        self.motor_on = np.asarray(all_m, dtype=np.float64)
        self.alt_msl = np.zeros(n, dtype=np.float64)
        self.alt_agl = np.zeros(n, dtype=np.float64)
        self.lat_deg = np.zeros(n, dtype=np.float64)
        self.lon_deg = np.zeros(n, dtype=np.float64)
        self.v_ned = np.zeros((n, 3), dtype=np.float64)
        self.vz = np.zeros(n, dtype=np.float64)
        self.az = np.zeros(n, dtype=np.float64)
        self.mach = np.zeros(n, dtype=np.float64)
        self.alpha_deg = np.zeros(n, dtype=np.float64)
        self.F_thrust_x = np.zeros(n, dtype=np.float64)
        self.F_aero_b = np.zeros((n, 3), dtype=np.float64)
        self.M_aero_cm_b = np.zeros((n, 3), dtype=np.float64)
        self.mass_kg = np.zeros(n, dtype=np.float64)
        self.x_cm_wrt_cdm = np.zeros(n, dtype=np.float64)
        self.reached_apogee = reached_apogee

        p_tel = np.ascontiguousarray(self._p_base, dtype=np.float64)
        p_tel_ptr = self.plant.dptr(p_tel)
        for i in range(n):
            ti = float(self.t[i])
            xi = self.x[i]
            p_tel[self._p_motor_on] = float(self.motor_on[i])
            if self._has_ext_aero and i >= n_rail_strict:
                F_ext, M_ext = self._compute_ext_wrench(ti, xi, p_tel, p_tel_ptr)
                for idx, slot in enumerate(self._p_ext_slots[:3]):
                    p_tel[slot] = F_ext[idx]
                for idx, slot in enumerate(self._p_ext_slots[3:]):
                    p_tel[slot] = M_ext[idx]
            else:
                for slot in self._p_ext_slots:
                    p_tel[slot] = 0.0

            dx = self.plant.rhs_ptr(ti, xi, p_tel_ptr)
            yi = self.plant.refresh_ptr(ti, xi, p_tel_ptr)

            self.alt_msl[i] = float(yi[self._y_alt])
            self.alt_agl[i] = self.alt_msl[i] - self.extracted.elevation_m
            self.lat_deg[i] = float(yi[self._y_lat])
            self.lon_deg[i] = float(yi[self._y_lon])
            self.v_ned[i] = [yi[j] for j in self._y_v_ned]
            self.vz[i] = -self.v_ned[i, 2]
            self.mach[i] = float(yi[self._y_mach])
            self.alpha_deg[i] = float(yi[self._y_alpha])
            self.F_thrust_x[i] = float(yi[self._y_F_thrust])
            self.F_aero_b[i] = [yi[j] for j in self._y_F_aero]
            self.M_aero_cm_b[i] = [yi[j] for j in self._y_M_aero]
            self.mass_kg[i] = float(yi[self._y_mass])
            self.x_cm_wrt_cdm[i] = float(yi[self._y_xcm])

            if i < n_rail_strict:
                self.az[i] = u_nose_up * a_rail_list[i]
            else:
                r_eci = xi[0:3]
                v_eci = xi[3:6]
                v_rel_eci = v_eci - np.cross(_OMEGA_E_VEC, r_eci)
                a_rel_eci = (
                    dx[3:6]
                    - 2.0 * np.cross(_OMEGA_E_VEC, v_rel_eci)
                    - np.cross(_OMEGA_E_VEC, np.cross(_OMEGA_E_VEC, r_eci))
                )
                C_in = ned_to_eci_dcm(math.radians(self.lat_deg[i]), math.radians(self.lon_deg[i]) + OMEGA_E * ti)
                a_ned = C_in.T @ a_rel_eci
                self.az[i] = -float(a_ned[2])

        idx_apo = int(np.argmax(self.alt_agl))
        self.apogee = float(self.alt_msl[idx_apo])
        self.apogee_agl = float(self.alt_agl[idx_apo])
        self.apogee_time = float(self.t[idx_apo])
        self.max_speed = float(np.max(np.linalg.norm(self.v_ned, axis=1)))
        self.max_vz = float(np.max(self.vz))
        self.max_az = float(np.max(self.az))
        self.telemetry_time_s = time.perf_counter() - t_tel0

    def _run(
        self,
        max_time: float,
        max_time_step: float,
        rtol: float,
        atol: float | np.ndarray,
        ode_solver: str,
    ) -> None:
        lat_rad = math.radians(self.extracted.lat_deg)
        lon_rad = math.radians(self.extracted.lon_deg)
        r_pad = lla_to_ecef(lat_rad, lon_rad, self.extracted.elevation_m, spherical_earth=self.use_spherical_earth)
        C_in0 = ned_to_eci_dcm(lat_rad, lon_rad)
        C_nb0 = launch_attitude_c_nb(self.inclination, self.heading, self.extracted.rail_button_phi_rad)
        u_nose_up = -float(C_nb0[2, 0])

        burn_end_s = self.extracted.burn_end_s
        self.out_of_rail_time = 0.0
        self.out_of_rail_velocity = 0.0

        t_rail0 = time.perf_counter()
        t_rail_list, x_rail_list, m_rail_list, a_rail_list, x0_6dof = self._run_rail_phase(
            r_pad, C_in0, C_nb0, burn_end_s
        )
        self.rail_time_s = time.perf_counter() - t_rail0
        n_rail_strict = max(0, len(t_rail_list) - 1) if self.out_of_rail_time > 0.0 else 0
        t_cur = t_rail_list[-1]

        p_work = np.ascontiguousarray(self._p_base, dtype=np.float64)
        for slot in self._p_ext_slots:
            p_work[slot] = 0.0
        p_ptr = self.plant.dptr(p_work)
        spherical = self.use_spherical_earth

        def make_apogee_event(t_min_event: float):
            def apogee_event(t_ev: float, x_ev: np.ndarray) -> float:
                return 1.0 if t_ev <= t_min_event else _eval_v_up_fast(t_ev, x_ev, spherical)

            apogee_event.terminal = True  # type: ignore[attr-defined]
            apogee_event.direction = -1.0  # type: ignore[attr-defined]
            return apogee_event

        all_t = list(t_rail_list)
        all_x = list(x_rail_list)
        all_m = list(m_rail_list)
        reached_apogee = False
        nfev_total = 0

        ab_during_burn = any(ab.t_on < burn_end_s for ab in self._fast_airbrakes)
        rhs_powered = self._make_free_flight_rhs(1.0, ab_during_burn, p_work, p_ptr)
        rhs_coast = self._make_free_flight_rhs(0.0, True, p_work, p_ptr)

        # Time strictly the free-flight 6-DoF ascent ODE integration (excluding rail & telemetry replay)
        t_solve0 = time.perf_counter()

        # Segment 1: Powered 6-DoF ascent [t_rail, burn_end_s]
        if t_cur < burn_end_s and t_cur < max_time:
            sol1 = solve_ivp(
                rhs_powered,
                (t_cur, min(burn_end_s, max_time)),
                x0_6dof,
                method=ode_solver,
                rtol=rtol,
                atol=atol,
                max_step=max_time_step,
                events=make_apogee_event(t_cur + 0.1),
            )
            if not sol1.success:
                raise RuntimeError(f"Powered 6-DoF integration failed: {sol1.message}")
            nfev_total += int(sol1.nfev)
            for i in range(1, sol1.t.size):
                all_t.append(float(sol1.t[i]))
                all_x.append(sol1.y[:, i].copy())
                all_m.append(1.0)
            t_cur = float(sol1.t[-1])
            x0_6dof = sol1.y[:, -1].copy()
            x0_6dof[6:10] /= np.linalg.norm(x0_6dof[6:10])
            if sol1.t_events and len(sol1.t_events[0]) > 0:
                reached_apogee = True

        # Segment 2+: Unpowered 6-DoF coast [burn_end_s, apogee], split at optional coast_knots
        p_work[self._p_ext_slots[0]] = 0.0
        t_coast_start = t_cur
        coast_stops = [tk for tk in self.coast_knots if t_cur + 1.0e-9 < tk < max_time] + [max_time]
        for t_stop in coast_stops:
            if reached_apogee or t_cur >= max_time - 1.0e-12:
                break
            sol2 = solve_ivp(
                rhs_coast,
                (t_cur, t_stop),
                x0_6dof,
                method=ode_solver,
                rtol=rtol,
                atol=atol,
                max_step=max_time_step,
                events=make_apogee_event(t_coast_start + 0.05),
            )
            if not sol2.success:
                raise RuntimeError(f"Coast 6-DoF integration failed: {sol2.message}")
            nfev_total += int(sol2.nfev)
            for i in range(1, sol2.t.size):
                all_t.append(float(sol2.t[i]))
                all_x.append(sol2.y[:, i].copy())
                all_m.append(0.0)
            t_cur = float(sol2.t[-1])
            x0_6dof = sol2.y[:, -1].copy()
            x0_6dof[6:10] /= np.linalg.norm(x0_6dof[6:10])
            if sol2.t_events and len(sol2.t_events[0]) > 0:
                reached_apogee = True

        self.solve_time_s = time.perf_counter() - t_solve0
        self.nfev = nfev_total
        self._populate_telemetry(all_t, all_x, all_m, a_rail_list, n_rail_strict, u_nose_up, reached_apogee)

    def altitude_agl(self, t: float | np.ndarray) -> np.ndarray | float:
        return np.interp(t, self.t, self.alt_agl)

    def vz_at(self, t: float | np.ndarray) -> np.ndarray | float:
        return np.interp(t, self.t, self.vz)

    def az_at(self, t: float | np.ndarray) -> np.ndarray | float:
        return np.interp(t, self.t, self.az)

    def latitude_at(self, t: float | np.ndarray) -> np.ndarray | float:
        return np.interp(t, self.t, self.lat_deg)

    def longitude_at(self, t: float | np.ndarray) -> np.ndarray | float:
        return np.interp(t, self.t, self.lon_deg)
