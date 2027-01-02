"""ctypes wrapper for Rumoca-generated c-ode shared libraries using dynamic slot lookup."""

from __future__ import annotations

import ctypes
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from sim.py.build_plants import PLANT_PREFIXES

DEFAULT_BUILD_DIR = Path(__file__).resolve().parent.parent.parent / "build"


def _parse_header(header_path: Path) -> tuple[str, int, int, int]:
    text = header_path.read_text()
    m_y = re.search(r"RUMOCA_([A-Z0-9_]+)_Y_LEN\s*=\s*(\d+)", text)
    m_p = re.search(r"RUMOCA_[A-Z0-9_]+_P_LEN\s*=\s*(\d+)", text)
    m_d = re.search(r"RUMOCA_[A-Z0-9_]+_DERIVATIVE_LEN\s*=\s*(\d+)", text)
    if not (m_y and m_p and m_d):
        raise ValueError(f"Could not parse Rumoca ODE dimensions from {header_path}")
    m_sym = re.search(r"int\s+([A-Za-z0-9_]+)_derivative_rhs\s*\(", text)
    if not m_sym:
        raise ValueError(f"Could not parse symbol prefix from {header_path}")
    return m_sym.group(1), int(m_y.group(2)), int(m_p.group(1)), int(m_d.group(1))


class CPlant:
    """Thin ctypes handle around a compiled Rumoca `c-ode` shared library."""

    def __init__(self, so_path: Path | str, header_path: Path | str) -> None:
        so_p = Path(so_path)
        hdr_p = Path(header_path)
        self.prefix, self.y_len, self.p_len, self.n_state = _parse_header(hdr_p)
        self.lib = ctypes.CDLL(str(so_p))

        dptr = ctypes.POINTER(ctypes.c_double)
        self._init_params = getattr(self.lib, f"{self.prefix}_init_params")
        self._init_params.argtypes = [dptr]
        self._init_params.restype = ctypes.c_int

        self._init_state = getattr(self.lib, f"{self.prefix}_init_state")
        self._init_state.argtypes = [dptr, dptr]
        self._init_state.restype = ctypes.c_int

        self._rhs = getattr(self.lib, f"{self.prefix}_derivative_rhs")
        self._rhs.argtypes = [ctypes.c_double, dptr, dptr, dptr]
        self._rhs.restype = ctypes.c_int

        self._refresh = getattr(self.lib, f"{self.prefix}_refresh_algebraics")
        self._refresh.argtypes = [ctypes.c_double, dptr, dptr]
        self._refresh.restype = ctypes.c_int

        self._y_slot = getattr(self.lib, f"{self.prefix}_y_slot")
        self._y_slot.argtypes = [ctypes.c_char_p]
        self._y_slot.restype = ctypes.c_int

        self._p_slot = getattr(self.lib, f"{self.prefix}_p_slot")
        self._p_slot.argtypes = [ctypes.c_char_p]
        self._p_slot.restype = ctypes.c_int

        default_arr = (ctypes.c_double * self.p_len).in_dll(self.lib, f"{self.prefix}_default_p")
        self.default_p = np.ctypeslib.as_array(default_arr).copy()

        self._y_buf = np.zeros(self.y_len, dtype=np.float64)
        self._dx_buf = np.zeros(self.n_state, dtype=np.float64)
        self._y_ptr = self._y_buf.ctypes.data_as(dptr)
        self._dx_ptr = self._dx_buf.ctypes.data_as(dptr)
        self._dptr = dptr

    @classmethod
    def from_build(cls, short: str, build_dir: Path | None = None) -> CPlant:
        """Load a compiled plant by short name from `PLANT_PREFIXES`."""
        bdir = DEFAULT_BUILD_DIR if build_dir is None else Path(build_dir)
        prefix = PLANT_PREFIXES[short]
        return cls(bdir / f"lib{short}_plant.so", bdir / f"c_{short}" / f"{prefix}_ode.h")

    def y_slot(self, name: str) -> int:
        idx = int(self._y_slot(name.encode("ascii")))
        if idx < 0:
            raise KeyError(f"Unknown y slot '{name}' in {self.prefix}")
        return idx

    def p_slot(self, name: str) -> int:
        idx = int(self._p_slot(name.encode("ascii")))
        if idx < 0:
            raise KeyError(f"Unknown p slot '{name}' in {self.prefix}")
        return idx

    def has_p_slot(self, name: str) -> bool:
        return int(self._p_slot(name.encode("ascii"))) >= 0

    def make_params(
        self,
        overrides: Mapping[str, float | np.ndarray | list[float] | tuple[float, ...]],
        *,
        ignore_unknown: bool = False,
        zero_nan_inputs: bool = True,
    ) -> np.ndarray:
        p = self.default_p.copy()
        if zero_nan_inputs:
            # Rumoca 0.11.1 initializes `input Real` slots in `default_p` to NaN.
            np.nan_to_num(p, copy=False, nan=0.0)
        for k, v in overrides.items():
            idx = int(self._p_slot(k.encode("ascii")))
            if idx < 0:
                if ignore_unknown:
                    continue
                raise KeyError(f"Unknown p slot '{k}' in {self.prefix}")
            arr = np.atleast_1d(np.asarray(v, dtype=np.float64)).ravel()
            p[idx : idx + arr.size] = arr
        rc = self._init_params(p.ctypes.data_as(self._dptr))
        if rc != 0:
            raise RuntimeError(f"init_params returned {rc}")
        return p

    def dptr(self, arr: np.ndarray) -> Any:
        """Return a cached ctypes double pointer for a C-contiguous float64 array.

        Caller must keep `arr` alive for as long as the returned pointer is used.
        """
        if arr.dtype != np.float64 or not arr.flags.c_contiguous:
            raise ValueError("dptr() requires a C-contiguous float64 numpy array")
        return arr.ctypes.data_as(self._dptr)

    def rhs_ptr(self, t: float, x: np.ndarray, p_ptr: Any) -> np.ndarray:
        self._y_buf[: self.n_state] = x
        rc = self._rhs(float(t), self._y_ptr, p_ptr, self._dx_ptr)
        if rc != 0:
            raise RuntimeError(f"derivative_rhs failed with {rc} at t={t}")
        return self._dx_buf.copy()

    def rhs_into(self, t: float, x: np.ndarray, p_ptr: Any, out_buf: np.ndarray) -> None:
        """Evaluate derivative_rhs directly into preallocated ``out_buf`` (zero allocation)."""
        self._y_buf[: self.n_state] = x
        rc = self._rhs(float(t), self._y_ptr, p_ptr, out_buf.ctypes.data_as(self._dptr))
        if rc != 0:
            raise RuntimeError(f"derivative_rhs failed with {rc} at t={t}")

    def rhs_into_ptr(self, t: float, x: np.ndarray, p_ptr: Any, out_ptr: Any) -> None:
        """Evaluate derivative_rhs directly into a cached ctypes ``out_ptr`` (fastest path)."""
        self._y_buf[: self.n_state] = x
        rc = self._rhs(float(t), self._y_ptr, p_ptr, out_ptr)
        if rc != 0:
            raise RuntimeError(f"derivative_rhs failed with {rc} at t={t}")

    def refresh_ptr(self, t: float, x: np.ndarray, p_ptr: Any) -> np.ndarray:
        """Evaluate algebraics using a cached parameter pointer; returns internal buffer view."""
        self._y_buf[: self.n_state] = x
        rc = self._refresh(float(t), self._y_ptr, p_ptr)
        if rc != 0:
            raise RuntimeError(f"refresh_algebraics failed with {rc} at t={t}")
        return self._y_buf

    def rhs(self, t: float, x: np.ndarray, p: np.ndarray) -> np.ndarray:
        self._y_buf[: self.n_state] = x
        rc = self._rhs(float(t), self._y_ptr, p.ctypes.data_as(self._dptr), self._dx_ptr)
        if rc != 0:
            raise RuntimeError(f"derivative_rhs failed with {rc} at t={t}")
        return self._dx_buf.copy()

    def refresh(self, t: float, x: np.ndarray, p: np.ndarray) -> np.ndarray:
        y = np.zeros(self.y_len, dtype=np.float64)
        y[: self.n_state] = x
        rc = self._refresh(float(t), y.ctypes.data_as(self._dptr), p.ctypes.data_as(self._dptr))
        if rc != 0:
            raise RuntimeError(f"refresh_algebraics failed with {rc} at t={t}")
        return y
