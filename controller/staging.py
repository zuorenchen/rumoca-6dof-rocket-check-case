"""External zero-delay staging & ideal 6-DoF wrench controller (Python mirror of controller/staging_controller.c)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import numpy as np

from common.quat import quat_to_dcm
from rocket_params import COAST_DURATION_S, DELTA_XCG_STAGE_M, S1_M_EMPTY, S2_M_EMPTY, S2_M_FULL


class FlightPhase(IntEnum):
    S1_BURN = 0
    COAST = 1
    S2_BURN = 2
    ORBIT = 3


@dataclass
class ControlCmd:
    stage1_cmd: float
    stage2_cmd: float
    staged_cmd: float
    F_ctrl_b: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    M_ctrl_b: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))


@dataclass
class StagingController:
    CMD_INPUT_NAMES = (
        "stage1_cmd", "stage2_cmd", "staged_cmd",
        "F_ctrl_bx", "F_ctrl_by", "F_ctrl_bz",
        "M_ctrl_bx", "M_ctrl_by", "M_ctrl_bz",
    )

    phase: FlightPhase = FlightPhase.S1_BURN
    t_bo1: float | None = None
    t_stage: float | None = None
    t_bo2: float | None = None
    coast_duration_s: float = COAST_DURATION_S
    s1_empty_mass_kg: float = S1_M_EMPTY
    s2_full_mass_kg: float = S2_M_FULL
    s2_empty_mass_kg: float = S2_M_EMPTY
    delta_xcg_stage_m: float = DELTA_XCG_STAGE_M

    @classmethod
    def cmd_slots(cls, plant: Any) -> dict[str, int]:
        """Look up parameter slots for all 9 external rocket control inputs."""
        return {k: plant.p_slot(k) for k in cls.CMD_INPUT_NAMES}

    def command(self, t: float | None = None, x: np.ndarray | None = None) -> ControlCmd:
        """Return ideal delay-free command vector (wrench hook ready for active GNC/TVC)."""
        _ = (t, x)
        if self.phase == FlightPhase.S1_BURN:
            return ControlCmd(1.0, 0.0, 0.0)
        if self.phase == FlightPhase.COAST:
            return ControlCmd(0.0, 0.0, 0.0)
        if self.phase == FlightPhase.S2_BURN:
            return ControlCmd(0.0, 1.0, 1.0)
        return ControlCmd(0.0, 0.0, 1.0)

    def apply_to_params(self, p: np.ndarray, slots: dict[str, int], cmd: ControlCmd) -> np.ndarray:
        p_out = p.copy()
        p_out[slots["stage1_cmd"]] = cmd.stage1_cmd
        p_out[slots["stage2_cmd"]] = cmd.stage2_cmd
        p_out[slots["staged_cmd"]] = cmd.staged_cmd
        p_out[slots["F_ctrl_bx"]] = cmd.F_ctrl_b[0]
        p_out[slots["F_ctrl_by"]] = cmd.F_ctrl_b[1]
        p_out[slots["F_ctrl_bz"]] = cmd.F_ctrl_b[2]
        p_out[slots["M_ctrl_bx"]] = cmd.M_ctrl_b[0]
        p_out[slots["M_ctrl_by"]] = cmd.M_ctrl_b[1]
        p_out[slots["M_ctrl_bz"]] = cmd.M_ctrl_b[2]
        return p_out

    def event_fn(self, t: float, x: np.ndarray, m_idx: int = 13) -> float:
        if self.phase == FlightPhase.S1_BURN:
            return float(x[m_idx] - self.s1_empty_mass_kg)
        if self.phase == FlightPhase.COAST:
            assert self.t_bo1 is not None
            return float((self.t_bo1 + self.coast_duration_s) - t)
        if self.phase == FlightPhase.S2_BURN:
            return float(x[m_idx] - self.s2_empty_mass_kg)
        return 1.0

    def transition(self, t: float, x: np.ndarray, m_idx: int = 13) -> np.ndarray:
        x_new = x.copy()
        if self.phase == FlightPhase.S1_BURN:
            self.t_bo1 = float(t)
            x_new[m_idx] = self.s1_empty_mass_kg
            self.phase = FlightPhase.COAST
        elif self.phase == FlightPhase.COAST:
            self.t_stage = float(t)
            dr_b = np.array([self.delta_xcg_stage_m, 0.0, 0.0], dtype=np.float64)
            C_ib = quat_to_dcm(x_new[6:10])
            x_new[0:3] += C_ib @ dr_b
            x_new[3:6] += C_ib @ np.cross(x_new[10:13], dr_b)
            x_new[m_idx] = self.s2_full_mass_kg
            self.phase = FlightPhase.S2_BURN
        elif self.phase == FlightPhase.S2_BURN:
            self.t_bo2 = float(t)
            x_new[m_idx] = self.s2_empty_mass_kg
            self.phase = FlightPhase.ORBIT
        return x_new
