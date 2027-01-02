"""Python ctypes wrapper for the NASA HL-20 DAVE-ML C99 aerodynamic database."""

from __future__ import annotations

import ctypes
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_SO = REPO_ROOT / "build" / "libhl20_aero.so"
VEHICLE_TOML = REPO_ROOT / "params" / "vehicle_hl20.toml"

from rocket_params import FT2M

M2FT = 1.0 / FT2M

INPUT_NAMES = (
    "ALP_UNLIM",
    "BETA",
    "XMACH",
    "PB",
    "QB",
    "RB",
    "VRW",
    "H_rwy",
    "DBFUL",
    "DBFUR",
    "DBFLL",
    "DBFLR",
    "DWFL",
    "DWFR",
    "DRUD",
    "DLG",
)
OUTPUT_NAMES = ("CL", "CD", "CY", "CR", "CM", "CN")


@dataclass(frozen=True)
class HL20VehicleParams:
    c_bar_m: float
    b_span_m: float
    S_ref_m2: float
    dxcg_fwd_m: float
    mass_kg: float
    Ixx_kg_m2: float
    Iyy_kg_m2: float
    Izz_kg_m2: float
    Ixy_kg_m2: float
    Iyz_kg_m2: float
    Izx_kg_m2: float
    x_mrc_frac: float
    x_cg_frac: float
    actuator_bw_rad_s: float
    actuator_rate_lim_deg_s: float
    dbfu_lim_deg: tuple[float, float]
    dbfl_lim_deg: tuple[float, float]
    dwf_lim_deg: tuple[float, float]
    drud_lim_deg: tuple[float, float]
    dlg_lim_deg: tuple[float, float]


def load_hl20_params(path: Path | None = None) -> HL20VehicleParams:
    data = tomllib.loads((path or VEHICLE_TOML).read_text(encoding="utf-8"))
    g = data["geometry"]
    m = data["mass_properties"]
    a = data["actuators"]
    return HL20VehicleParams(
        c_bar_m=float(g["c_bar_m"]),
        b_span_m=float(g["b_span_m"]),
        S_ref_m2=float(g["S_ref_m2"]),
        dxcg_fwd_m=float(g["dxcg_fwd_m"]),
        mass_kg=float(m["mass_kg"]),
        Ixx_kg_m2=float(m["Ixx_kg_m2"]),
        Iyy_kg_m2=float(m["Iyy_kg_m2"]),
        Izz_kg_m2=float(m["Izz_kg_m2"]),
        Ixy_kg_m2=float(m["Ixy_kg_m2"]),
        Iyz_kg_m2=float(m["Iyz_kg_m2"]),
        Izx_kg_m2=float(m["Izx_kg_m2"]),
        x_mrc_frac=float(g["x_mrc_frac"]),
        x_cg_frac=float(g["x_cg_frac"]),
        actuator_bw_rad_s=float(a["bandwidth_rad_s"]),
        actuator_rate_lim_deg_s=float(a["rate_limit_deg_s"]),
        dbfu_lim_deg=(float(a["dbfu_lim_deg"][0]), float(a["dbfu_lim_deg"][1])),
        dbfl_lim_deg=(float(a["dbfl_lim_deg"][0]), float(a["dbfl_lim_deg"][1])),
        dwf_lim_deg=(float(a["dwf_lim_deg"][0]), float(a["dwf_lim_deg"][1])),
        drud_lim_deg=(float(a["drud_lim_deg"][0]), float(a["drud_lim_deg"][1])),
        dlg_lim_deg=(float(a["dlg_lim_deg"][0]), float(a["dlg_lim_deg"][1])),
    )


class HL20AeroModel:
    """Zero-allocation ctypes handle around `build/libhl20_aero.so`."""

    def __init__(self, so_path: Path | None = None) -> None:
        self.lib = ctypes.CDLL(str(so_path or DEFAULT_SO))
        dptr = ctypes.POINTER(ctypes.c_double)
        self._eval = self.lib.hl20_aero_eval
        self._eval.argtypes = [dptr, dptr]
        self._eval.restype = None
        self._dptr = dptr
        self._in = np.zeros(16, dtype=np.float64)
        self._out = np.zeros(6, dtype=np.float64)
        self._in_ptr = self._in.ctypes.data_as(dptr)
        self._out_ptr = self._out.ctypes.data_as(dptr)

    def eval_raw(
        self,
        alpha_deg: float,
        beta_deg: float,
        mach: float,
        p_rad_s: float,
        q_rad_s: float,
        r_rad_s: float,
        vrw_fps: float,
        h_rwy_ft: float,
        dbful_deg: float = 0.0,
        dbfur_deg: float = 0.0,
        dbfll_deg: float = 0.0,
        dbflr_deg: float = 0.0,
        dwfl_deg: float = 0.0,
        dwfr_deg: float = 0.0,
        drud_deg: float = 0.0,
        dlg_deg: float = 0.0,
    ) -> np.ndarray:
        """Evaluate {CL, CD, CY, CR, CM, CN} in native DAVE-ML units."""
        buf = self._in
        buf[0] = alpha_deg
        buf[1] = beta_deg
        buf[2] = mach
        buf[3] = p_rad_s
        buf[4] = q_rad_s
        buf[5] = r_rad_s
        buf[6] = vrw_fps
        buf[7] = h_rwy_ft
        buf[8] = dbful_deg
        buf[9] = dbfur_deg
        buf[10] = dbfll_deg
        buf[11] = dbflr_deg
        buf[12] = dwfl_deg
        buf[13] = dwfr_deg
        buf[14] = drud_deg
        buf[15] = dlg_deg
        self._eval(self._in_ptr, self._out_ptr)
        return self._out

    def eval_si(
        self,
        alpha_deg: float,
        beta_deg: float,
        mach: float,
        omega_b_rad_s: np.ndarray | tuple[float, float, float],
        tas_m_s: float,
        alt_m: float,
        controls_deg: np.ndarray | tuple[float, ...],
    ) -> np.ndarray:
        """Evaluate {CL, CD, CY, CR, CM, CN} from SI flight-state inputs."""
        return self.eval_raw(
            alpha_deg=float(alpha_deg),
            beta_deg=float(beta_deg),
            mach=float(mach),
            p_rad_s=float(omega_b_rad_s[0]),
            q_rad_s=float(omega_b_rad_s[1]),
            r_rad_s=float(omega_b_rad_s[2]),
            vrw_fps=max(float(tas_m_s) * M2FT, 1.0),
            h_rwy_ft=max(float(alt_m) * M2FT, 0.0),
            dbful_deg=float(controls_deg[0]),
            dbfur_deg=float(controls_deg[1]),
            dbfll_deg=float(controls_deg[2]),
            dbflr_deg=float(controls_deg[3]),
            dwfl_deg=float(controls_deg[4]),
            dwfr_deg=float(controls_deg[5]),
            drud_deg=float(controls_deg[6]),
            dlg_deg=float(controls_deg[7]) if len(controls_deg) > 7 else 0.0,
        )
