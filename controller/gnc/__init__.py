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

from controller.gnc.attitude import TVCAttitudeController, TVCControlGains
from controller.gnc.c_bridge import CAscentGNCController
from controller.gnc.executive import AscentGNCController, initial_imu_state_from_cm
from controller.gnc.filters import ErrorStateMEKF, ManifoldUKF
from controller.gnc.guidance import AscentGuidance, GuidanceConfig, predict_kepler_apogee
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
from controller.gnc.specs import DEFAULT_GPS_POS_VRS_M, DEFAULT_IMU_POS_VRS_M

__all__ = [
    "DEFAULT_GPS_POS_VRS_M",
    "DEFAULT_IMU_POS_VRS_M",
    "AscentGNCController",
    "AscentGuidance",
    "CAscentGNCController",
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
    "quat_conj",
    "quat_mul",
    "quat_norm",
    "so3_exp",
    "so3_log",
]
