"""Optional RocketPy -> Rumoca 6-DoF ECI/WGS-84/J2 ascent bridge."""

from .extractor import RocketPyExtractedParams, extract_rocketpy_params
from .rumoca_flight import (
    RumocaAscentFlight,
    euler313_to_dcm,
    launch_attitude_c_nb,
    quat_to_dcm,
)
from .validate_examples import compare_with_telemetry

__all__ = [
    "RocketPyExtractedParams",
    "RumocaAscentFlight",
    "compare_with_telemetry",
    "euler313_to_dcm",
    "extract_rocketpy_params",
    "launch_attitude_c_nb",
    "quat_to_dcm",
]
