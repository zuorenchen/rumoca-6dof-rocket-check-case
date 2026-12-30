"""Python glue, shared specs, and ctypes bridge for the C99 flight-computer GNC controller.

The full closed-loop GNC flight software (G + N + C: MEKF/UKF navigation,
gravity-turn/PEG/GEMS guidance, cascaded TVC attitude control, and multi-rate
executive) lives in pure, static-allocation C99 under ``controller/gnc_c/``
and compiles to ``build/libgnc_controller.so``.

``CAscentGNCController`` consumes only sensor readings (IMU & GPS) and returns
``TVCCommand``; it has zero access to true plant states.
"""

from controller.gnc.c_bridge import CAscentGNCController
from controller.gnc.ins_backend import RumocaINSBackend
from controller.gnc.manifold import (
    GNCPhase,
    NavFilterKind,
    TVCCommand,
    boxminus,
    boxplus,
    quat_conj,
    quat_mul,
    quat_norm,
    so3_exp,
    so3_log,
)
from controller.gnc.specs import (
    DEFAULT_GPS_POS_VRS_M,
    DEFAULT_IMU_POS_VRS_M,
    GuidanceConfig,
    TVCControlGains,
    initial_imu_state_from_cm,
)

__all__ = [
    "DEFAULT_GPS_POS_VRS_M",
    "DEFAULT_IMU_POS_VRS_M",
    "CAscentGNCController",
    "GNCPhase",
    "GuidanceConfig",
    "NavFilterKind",
    "RumocaINSBackend",
    "TVCCommand",
    "TVCControlGains",
    "boxminus",
    "boxplus",
    "initial_imu_state_from_cm",
    "quat_conj",
    "quat_mul",
    "quat_norm",
    "so3_exp",
    "so3_log",
]
