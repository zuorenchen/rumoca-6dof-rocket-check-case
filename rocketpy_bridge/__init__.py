"""Optional RocketPy -> Rumoca 6-DoF ECI/WGS-84/J2 ascent bridge."""

from . import _common as _common
from .c_runner import (
    C99AscentResult,
    RocketPyCRunner,
    build_c99_config_from_extracted,
    run_ascent_c99,
    run_monte_carlo_c99,
)
from .extractor import RocketPyExtractedParams, extract_rocketpy_params
from .rumoca_flight import (
    ROCKETPY_DEFAULT_ATOL,
    RumocaAscentFlight,
    euler313_to_dcm,
    launch_attitude_c_nb,
    quat_to_dcm,
)
from .validate_examples import AscentMetrics, compare_with_telemetry

__all__ = [
    "ROCKETPY_DEFAULT_ATOL",
    "AscentMetrics",
    "C99AscentResult",
    "RocketPyCRunner",
    "RocketPyExtractedParams",
    "RumocaAscentFlight",
    "build_c99_config_from_extracted",
    "compare_with_telemetry",
    "euler313_to_dcm",
    "extract_rocketpy_params",
    "launch_attitude_c_nb",
    "quat_to_dcm",
    "run_ascent_c99",
    "run_monte_carlo_c99",
]
