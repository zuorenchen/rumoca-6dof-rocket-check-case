"""NASA TM-107580 inspired HL-20 flight control system, mixer, and actuator dynamics.

Implements the subsonic/supersonic structure documented in NASA-TM-107580 (pp. 15–16):
- Longitudinal pitch SAS (pitch rate + normal-load-factor / AoA tracking with qbar gain scheduling)
- Lateral-directional rate damping (roll damper + washed-out yaw damper)
- Control mixer mapping (elevon, aileron, speedbrake, rudder) -> 7 surface commands
  with roll priority over speedbrake and upper/lower body flap split
- First-order actuators: 20 rad/s bandwidth (tau = 0.05 s), 20 deg/s rate limit,
  exact position limits (upper body flaps [-60, 0], lower [0, 60], wing/rudder [-30, 30] deg).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


@dataclass
class HL20ActuatorState:
    """First-order rate- and position-limited surface actuators (7 surfaces + gear)."""

    pos_deg: np.ndarray = field(default_factory=lambda: np.zeros(8, dtype=np.float64))
    bw_rad_s: float = 20.0
    rate_lim_deg_s: float = 20.0
    # [DBFUL, DBFUR, DBFLL, DBFLR, DWFL, DWFR, DRUD, DLG]
    lo_deg: tuple[float, ...] = (-60.0, -60.0, 0.0, 0.0, -30.0, -30.0, -30.0, 0.0)
    hi_deg: tuple[float, ...] = (0.0, 0.0, 60.0, 60.0, 30.0, 30.0, 30.0, 90.0)

    def reset(self, pos_deg: np.ndarray) -> None:
        self.pos_deg = np.asarray(pos_deg, dtype=np.float64).copy()

    def step(self, cmd_deg: np.ndarray, dt: float) -> np.ndarray:
        for i in range(7):
            c = _clip(float(cmd_deg[i]), self.lo_deg[i], self.hi_deg[i])
            rate = _clip(self.bw_rad_s * (c - self.pos_deg[i]), -self.rate_lim_deg_s, self.rate_lim_deg_s)
            self.pos_deg[i] = _clip(self.pos_deg[i] + rate * dt, self.lo_deg[i], self.hi_deg[i])
        self.pos_deg[7] = _clip(float(cmd_deg[7]), self.lo_deg[7], self.hi_deg[7])
        return self.pos_deg


def mix_controls_deg(
    de_deg: float,
    da_deg: float,
    dr_deg: float,
    dsb_deg: float,
    mach: float,
    de_trim_deg: float = 0.0,
    dbfu_trim_deg: float = 0.0,
    dbfl_trim_deg: float = 0.0,
    dlg_deg: float = 0.0,
) -> np.ndarray:
    """Mix longitudinal, lateral, directional, and speedbrake commands into 8 surface angles.

    Follows TM-107580 p. 15–16:
    - Subsonic (M < 1.0): diagonally opposite body flaps produce roll (UL + LR for left roll).
    - Supersonic (M >= 1.2): same-side upper+lower body flaps produce yaw -> dihedral roll.
    - Roll priority over speedbrake (speedbrake authority reduced by |da|).
    - Sign conventions: flaps + = TED, rudder + = TEL.
    """
    # Pitch goes to wing flaps (elevons); positive de = TED = nose-down.
    dwf_cmd = _clip(de_trim_deg + de_deg, -30.0, 30.0)
    dwfl = dwf_cmd
    dwfr = dwf_cmd

    # Speedbrake authority reduced by |da| (roll priority)
    sb_eff = max(0.0, min(60.0, dsb_deg - abs(da_deg)))
    # Symmetric upper/lower body flap bias around trim
    up_base = _clip(dbfu_trim_deg - 0.5 * sb_eff, -60.0, 0.0)
    lo_base = _clip(dbfl_trim_deg + 0.5 * sb_eff, 0.0, 60.0)

    # Blend roll mixing smoothly across transonic band [0.95, 1.20]
    w_sup = _clip((mach - 0.95) / 0.25, 0.0, 1.0)
    w_sub = 1.0 - w_sup

    # Positive da -> right wing down (positive roll moment CR):
    #   subsonic: UR down (+), LR up (-), UL up (-), LL down (+) -> diag pair
    #   supersonic: right pair creates drag/right yaw -> dihedral right roll
    dbful = up_base + w_sub * (-da_deg) + w_sup * (0.0 if da_deg > 0.0 else da_deg)
    dbfur = up_base + w_sub * (+da_deg) + w_sup * (-da_deg if da_deg > 0.0 else 0.0)
    dbfll = lo_base + w_sub * (+da_deg) + w_sup * (0.0 if da_deg > 0.0 else -da_deg)
    dbflr = lo_base + w_sub * (-da_deg) + w_sup * (da_deg if da_deg > 0.0 else 0.0)

    # Assist nose-up pitch demand with upper body flaps when elevons saturate TEU
    if de_trim_deg + de_deg < -28.0:
        assist = _clip((de_trim_deg + de_deg) + 28.0, -30.0, 0.0)
        dbful += assist
        dbfur += assist

    return np.array(
        [
            _clip(dbful, -60.0, 0.0),
            _clip(dbfur, -60.0, 0.0),
            _clip(dbfll, 0.0, 60.0),
            _clip(dbflr, 0.0, 60.0),
            _clip(dwfl, -30.0, 30.0),
            _clip(dwfr, -30.0, 30.0),
            _clip(dr_deg, -30.0, 30.0),
            _clip(dlg_deg, 0.0, 90.0),
        ],
        dtype=np.float64,
    )


class HL20FlightControlSystem:
    """Simplified TM-107580 NZQ + roll/yaw SAS controller for closed-loop validation."""

    def __init__(
        self,
        trim_controls_deg: np.ndarray,
        alpha_trim_deg: float,
        qbar_ref_pa: float,
    ) -> None:
        self.trim_ctrl = np.asarray(trim_controls_deg, dtype=np.float64).copy()
        self.dbfu_trim = float(0.5 * (self.trim_ctrl[0] + self.trim_ctrl[1]))
        self.dbfl_trim = float(0.5 * (self.trim_ctrl[2] + self.trim_ctrl[3]))
        self.de_trim = float(0.5 * (self.trim_ctrl[4] + self.trim_ctrl[5]))
        self.alpha_trim_deg = float(alpha_trim_deg)
        self.qbar_ref_pa = max(float(qbar_ref_pa), 500.0)
        self.actuators = HL20ActuatorState()
        self.actuators.reset(self.trim_ctrl)
        self.r_wash_state = 0.0
        self.int_alpha = 0.0

    def reset(self, trim_controls_deg: np.ndarray | None = None) -> None:
        if trim_controls_deg is not None:
            self.trim_ctrl = np.asarray(trim_controls_deg, dtype=np.float64).copy()
        self.actuators.reset(self.trim_ctrl)
        self.r_wash_state = 0.0
        self.int_alpha = 0.0

    def update(
        self,
        alpha_deg: float,
        beta_deg: float,
        p_rad_s: float,
        q_rad_s: float,
        r_rad_s: float,
        mach: float,
        qbar_pa: float,
        pitch_stick_cmd: float,
        roll_cmd: float,
        yaw_cmd: float,
        dsb_cmd_deg: float,
        dt: float,
    ) -> np.ndarray:
        """Compute actuator-filtered 8-surface deflection vector [deg].

        pitch_stick_cmd: positive AFT -> nose-up (+alpha, negative de_deg = TEU).
        """
        # Dynamic-pressure scheduling factor (prevents excessive gain at high qbar)
        q_scale = _clip(self.qbar_ref_pa / max(qbar_pa, 200.0), 0.25, 2.5)

        # Target AoA follows trim + pilot pitch pulse; positive pitch rate q damped
        alpha_ref = self.alpha_trim_deg + 4.0 * pitch_stick_cmd
        alpha_err = alpha_ref - alpha_deg
        if abs(alpha_err) < 8.0 and abs(pitch_stick_cmd) < 1e-6:
            self.int_alpha = _clip(self.int_alpha + alpha_err * dt, -5.0, 5.0)

        # Negative elevon (TEU) creates nose-up moment (+CM)
        q_deg_s = np.degrees(q_rad_s)
        de_deg = q_scale * (
            -1.6 * alpha_err
            - 0.35 * self.int_alpha
            + 0.75 * q_deg_s
        )
        # Direct stick feedforward (AFT = + -> TEU = -)
        de_deg -= 6.0 * pitch_stick_cmd * q_scale

        # Roll rate damper
        p_deg_s = np.degrees(p_rad_s)
        da_deg = q_scale * (0.25 * roll_cmd + 0.35 * p_deg_s)

        # Yaw damper with 2-second washout (TM-107580 p. 15)
        tau_wo = 2.0
        self.r_wash_state += ((r_rad_s - self.r_wash_state) / tau_wo) * dt
        r_wo_deg_s = np.degrees(r_rad_s - self.r_wash_state)
        dr_deg = q_scale * (10.0 * yaw_cmd + 0.65 * r_wo_deg_s + 0.45 * beta_deg)

        cmd = mix_controls_deg(
            de_deg=de_deg,
            da_deg=da_deg,
            dr_deg=dr_deg,
            dsb_deg=dsb_cmd_deg,
            mach=mach,
            de_trim_deg=self.de_trim,
            dbfu_trim_deg=self.dbfu_trim,
            dbfl_trim_deg=self.dbfl_trim,
            dlg_deg=0.0,
        )
        return self.actuators.step(cmd, dt)
