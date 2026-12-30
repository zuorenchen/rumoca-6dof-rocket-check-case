"""Fast pre-sampled 2D bilinear AirBrakes drag table for RocketPy-to-Rumoca flights."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .c_runner import extract_airbrakes_grid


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
