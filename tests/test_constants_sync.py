"""Cross-language parameter sync, CM lever-arm parity, and C/Python ctypes ABI layout tests."""

from __future__ import annotations

import ctypes
import math
import re
import subprocess
from pathlib import Path

import numpy as np

import rocket_params as rp
from controller.gnc import c_bridge as cb
from controller.gnc import specs as sp
from sim.py.plant_wrapper import CPlant
from tools import gen_params

REPO_ROOT = Path(__file__).resolve().parent.parent


def _parse_mo_scalars(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    text = path.read_text(encoding="utf-8")
    for m in re.finditer(r"^\s*constant\s+Real\s+(\w+)\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*[;\"]", text, re.MULTILINE):
        out[m.group(1)] = float(m.group(2))
    for m in re.finditer(r"^\s+(\w+)\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*[,)]?\s*$", text, re.MULTILINE):
        out.setdefault(m.group(1), float(m.group(2)))
    return out


def _parse_c_macros(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    text = path.read_text(encoding="utf-8")
    for m in re.finditer(r"^\s*#define\s+(GNC_\w+)\s+([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*$", text, re.MULTILINE):
        out[m.group(1)] = float(m.group(2))
    return out


def test_generated_params_up_to_date() -> None:
    assert gen_params.main(["--check"]) == 0


def test_constants_match_across_mo_c_and_python() -> None:
    mo_c = _parse_mo_scalars(REPO_ROOT / "RocketModel" / "Constants.mo")
    mo_v = _parse_mo_scalars(REPO_ROOT / "RocketModel" / "Generated" / "VehicleNESC.mo")
    mo_e = _parse_mo_scalars(REPO_ROOT / "RocketModel" / "Generated" / "VehicleTwoStageLV.mo")
    c_m = _parse_c_macros(REPO_ROOT / "controller" / "gnc_c" / "gnc_params.h")

    checks = [
        ("pi", "GNC_PI", rp.PI),
        ("re", "GNC_RE_WGS84", rp.RE_WGS84),
        ("inv_f", "GNC_INV_F", rp.INV_F),
        ("r_sphere", "GNC_R_SPHERE", rp.R_SPHERE),
        ("omega_e", "GNC_OMEGA_E", rp.OMEGA_E),
        ("mu", "GNC_MU_WGS84", rp.MU_WGS84),
        ("J2", "GNC_J2_WGS84", rp.J2_WGS84),
        ("g0_prop", "GNC_G0_STD", rp.G0_STD),
        ("r0_us76", "GNC_R0_US76", rp.R0_US76),
        ("ft2m", "GNC_FT2M", rp.FT2M),
        ("lbf2N", "GNC_LBF2N", rp.LBF2N),
    ]
    for mo_k, c_k, py_v in checks:
        assert math.isclose(mo_c[mo_k], py_v, rel_tol=0.0, abs_tol=0.0), mo_k
        assert math.isclose(c_m[c_k], py_v, rel_tol=0.0, abs_tol=0.0), c_k

    veh_checks = [
        ("radius_m", "GNC_VEHICLE_RADIUS_M", rp.VEHICLE_RADIUS_M),
        ("coast_duration_s", "GNC_COAST_DURATION_S", rp.COAST_DURATION_S),
        ("k_jet", "GNC_K_JET", rp.K_JET),
        ("s1_m_full", "GNC_S1_M_FULL", rp.S1_M_FULL),
        ("s1_m_empty", "GNC_S1_M_EMPTY", rp.S1_M_EMPTY),
        ("s1_iyy_full", "GNC_S1_IYY_FULL", rp.S1_IYY_FULL),
        ("s1_iyy_empty", "GNC_S1_IYY_EMPTY", rp.S1_IYY_EMPTY),
        ("s1_xcg_full", "GNC_S1_XCG_FULL", rp.S1_XCG_FULL),
        ("s1_xcg_empty", "GNC_S1_XCG_EMPTY", rp.S1_XCG_EMPTY),
        ("s1_thrust_n", "GNC_S1_THRUST_N", rp.S1_THRUST_N),
        ("s1_isp_s", "GNC_S1_ISP_S", rp.S1_ISP_S),
        ("s1_x_noz_vrs_m", "GNC_S1_XNOZ_VRS_M", rp.S1_XNOZ_VRS_M),
        ("s2_m_full", "GNC_S2_M_FULL", rp.S2_M_FULL),
        ("s2_m_empty", "GNC_S2_M_EMPTY", rp.S2_M_EMPTY),
        ("s2_iyy_full", "GNC_S2_IYY_FULL", rp.S2_IYY_FULL),
        ("s2_iyy_empty", "GNC_S2_IYY_EMPTY", rp.S2_IYY_EMPTY),
        ("s2_xcg_full", "GNC_S2_XCG_FULL", rp.S2_XCG_FULL),
        ("s2_xcg_empty", "GNC_S2_XCG_EMPTY", rp.S2_XCG_EMPTY),
        ("s2_thrust_n", "GNC_S2_THRUST_N", rp.S2_THRUST_N),
        ("s2_isp_s", "GNC_S2_ISP_S", rp.S2_ISP_S),
        ("s2_x_noz_vrs_m", "GNC_S2_XNOZ_VRS_M", rp.S2_XNOZ_VRS_M),
    ]
    for mo_k, c_k, py_v in veh_checks:
        assert math.isclose(mo_v[mo_k], py_v, rel_tol=0.0, abs_tol=0.0), mo_k
        assert math.isclose(c_m[c_k], py_v, rel_tol=0.0, abs_tol=0.0), c_k

    ve = rp.VEHICLE_TWO_STAGE_LV
    el_checks = [
        ("s1_m_full", "GNC_TS_S1_M_FULL", ve["stage1"]["m_full_kg"]),
        ("s1_m_empty", "GNC_TS_S1_M_EMPTY", ve["stage1"]["m_empty_kg"]),
        ("s1_thrust_n", "GNC_TS_S1_THRUST_N", ve["stage1"]["thrust_n"]),
        ("s1_isp_s", "GNC_TS_S1_ISP_S", ve["stage1"]["isp_s"]),
        ("s2_m_full", "GNC_TS_S2_M_FULL", ve["stage2"]["m_full_kg"]),
        ("s2_m_empty", "GNC_TS_S2_M_EMPTY", ve["stage2"]["m_empty_kg"]),
        ("s2_thrust_n", "GNC_TS_S2_THRUST_N", ve["stage2"]["thrust_n"]),
        ("s2_isp_s", "GNC_TS_S2_ISP_S", ve["stage2"]["isp_s"]),
        ("throttle_min", "GNC_TS_MIN_THROTTLE", ve["throttle"]["min_throttle"]),
    ]
    for mo_k, c_k, py_v in el_checks:
        assert math.isclose(mo_e[mo_k], float(py_v), rel_tol=0.0, abs_tol=0.0), mo_k
        assert math.isclose(c_m[c_k], float(py_v), rel_tol=0.0, abs_tol=0.0), c_k


def test_cm_station_and_inertia_parity_mo_py_c(tmp_path: Path) -> None:
    """Verify Modelica x_cm_vrs_m, Python specs.cm_x_vrs_m, and C gnc_cm_x_vrs_m match."""
    probe_c = tmp_path / "cm_probe.c"
    probe_so = tmp_path / "cm_probe.so"
    probe_c.write_text(
        """
#include "gnc_types.h"
double probe_cm(double m, int staged) { return gnc_cm_x_vrs_m(m, staged); }
double probe_iyy(double m, int staged) { return gnc_inertia_yy_kgm2(m, staged); }
double probe_noz(double m, int staged) { return gnc_nozzle_lever_arm_m(m, staged); }
""",
        encoding="utf-8",
    )
    subprocess.run(
        ["gcc", "-O2", "-std=c99", "-fPIC", "-shared", "-Icontroller/gnc_c", str(probe_c), "-o", str(probe_so)],
        cwd=REPO_ROOT,
        check=True,
    )
    lib = ctypes.CDLL(str(probe_so))
    for fn in (lib.probe_cm, lib.probe_iyy, lib.probe_noz):
        fn.argtypes = [ctypes.c_double, ctypes.c_int]
        fn.restype = ctypes.c_double

    ap = CPlant.from_build("autonomous_rocket")
    st_m = ap.y_slot("m")
    y_xcm = ap.y_slot("x_cm_vrs_m")

    zero_inputs = {
        "delta_cmd_y": 0.0, "delta_cmd_z": 0.0,
        "imu_n_accel_sx": 0.0, "imu_n_accel_sy": 0.0, "imu_n_accel_sz": 0.0,
        "imu_n_gyro_sx": 0.0, "imu_n_gyro_sy": 0.0, "imu_n_gyro_sz": 0.0,
        "imu_w_ba_x": 0.0, "imu_w_ba_y": 0.0, "imu_w_ba_z": 0.0,
        "imu_w_bg_x": 0.0, "imu_w_bg_y": 0.0, "imu_w_bg_z": 0.0,
        "gps_n_pos_x": 0.0, "gps_n_pos_y": 0.0, "gps_n_pos_z": 0.0,
        "gps_n_vel_x": 0.0, "gps_n_vel_y": 0.0, "gps_n_vel_z": 0.0,
        "gps_w_bp_x": 0.0, "gps_w_bp_y": 0.0, "gps_w_bp_z": 0.0,
    }
    cases = [
        (False, [100000.0, rp.S1_M_EMPTY, 200000.0, rp.S1_M_FULL, 350000.0]),
        (True, [10000.0, rp.S2_M_EMPTY, 50000.0, rp.S2_M_FULL, 120000.0]),
    ]
    for staged, masses in cases:
        p = ap.make_params({**zero_inputs, "staged_cmd": 1.0 if staged else 0.0})
        for m in masses:
            x = np.zeros(ap.n_state, dtype=np.float64)
            x[0] = rp.RE_WGS84
            x[6] = 1.0
            x[st_m] = m
            y = ap.refresh(0.0, x, p)
            mo_xcm = float(y[y_xcm])
            py_xcm = sp.cm_x_vrs_m(m, staged)
            c_xcm = float(lib.probe_cm(m, int(staged)))
            assert math.isclose(mo_xcm, py_xcm, rel_tol=1e-13, abs_tol=1e-13)
            assert math.isclose(c_xcm, py_xcm, rel_tol=1e-15, abs_tol=1e-15)
            assert math.isclose(float(lib.probe_iyy(m, int(staged))), sp.inertia_yy_kgm2(m, staged), rel_tol=1e-15)
            assert math.isclose(float(lib.probe_noz(m, int(staged))), sp.nozzle_lever_arm_m(m, staged), rel_tol=1e-15)


def test_c_bridge_struct_layout_matches_gnc_types_h(tmp_path: Path) -> None:
    """Assert exact sizeof() parity between gnc_types.h and c_bridge.py ctypes mirrors."""
    struct_pairs = [
        ("GNCIMUSpec", cb._GNCIMUSpec),
        ("GNCGPSSpec", cb._GNCGPSSpec),
        ("GNCGuidanceConfig", cb._GNCGuidanceConfig),
        ("GNCControlGains", cb._GNCControlGains),
        ("GNCVehicleConfig", cb._GNCVehicleConfig),
        ("GNCBiquad", cb._GNCBiquad),
        ("GNCNotchConfig", cb._GNCNotchConfig),
        ("GNCIMUReading", cb._GNCIMUReading),
        ("GNCGPSReading", cb._GNCGPSReading),
        ("GNCTVCCommand", cb._GNCTVCCommand),
        ("GNCNavState", cb._GNCNavState),
        ("GNCGuidanceState", cb._GNCGuidanceState),
        ("GNCAttitudeState", cb._GNCAttitudeState),
        ("GNCEngineState", cb._GNCEngineState),
    ]
    lines = ['#include <stdio.h>', '#include <stddef.h>', '#include "gnc_types.h"', 'int main(void) {']
    for c_name, _ in struct_pairs:
        lines.append(f'  printf("{c_name}:%zu\\n", sizeof({c_name}));')
    lines.append('  printf("GNCNavState.x:%zu\\n", offsetof(GNCNavState, x));')
    lines.append('  printf("GNCNavState.P:%zu\\n", offsetof(GNCNavState, P));')
    lines.append('  printf("GNCEngineState.phase:%zu\\n", offsetof(GNCEngineState, phase));')
    lines.append('  printf("GNCEngineState.m_hat:%zu\\n", offsetof(GNCEngineState, m_hat));')
    lines.append('  printf("GNCEngineState.delta_cmd:%zu\\n", offsetof(GNCEngineState, delta_cmd));')
    lines.append('  printf("GNCEngineState.throttle_cmd:%zu\\n", offsetof(GNCEngineState, throttle_cmd));')
    lines.append('  return 0;\n}')

    src = tmp_path / "layout.c"
    exe = tmp_path / "layout"
    src.write_text("\n".join(lines), encoding="utf-8")
    subprocess.run(
        ["gcc", "-std=c99", "-Icontroller/gnc_c", str(src), "-o", str(exe)],
        cwd=REPO_ROOT,
        check=True,
    )
    out = subprocess.check_output([str(exe)], text=True).strip().splitlines()
    reported = {k: int(v) for k, v in (line.split(":") for line in out)}

    for c_name, py_cls in struct_pairs:
        assert ctypes.sizeof(py_cls) == reported[c_name], f"sizeof mismatch for {c_name}"
    assert cb._GNCNavState.x.offset == reported["GNCNavState.x"]
    assert cb._GNCNavState.P.offset == reported["GNCNavState.P"]
    assert cb._GNCEngineState.phase.offset == reported["GNCEngineState.phase"]
    assert cb._GNCEngineState.m_hat.offset == reported["GNCEngineState.m_hat"]
    assert cb._GNCEngineState.delta_cmd.offset == reported["GNCEngineState.delta_cmd"]
    assert cb._GNCEngineState.throttle_cmd.offset == reported["GNCEngineState.throttle_cmd"]
