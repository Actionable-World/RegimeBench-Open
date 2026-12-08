"""RegimeBench-Open: Contamination-resistant benchmark for probabilistic market regime forecasting."""

from regimebench.taxonomy import (
    ALL_HORIZONS,
    HORIZON_EMBARGO_STEPS,
    HORIZON_PROFILES,
    HORIZON_TO_MINUTES,
    HORIZONS,
    INTRADAY_HORIZONS,
    MICRO_HORIZONS,
    Horizon,
    HorizonProfile,
    horizon_profile_dict,
)

__version__ = "0.2.0"

__all__ = [
    "ALL_HORIZONS",
    "HORIZONS",
    "HORIZON_EMBARGO_STEPS",
    "HORIZON_PROFILES",
    "HORIZON_TO_MINUTES",
    "INTRADAY_HORIZONS",
    "MICRO_HORIZONS",
    "Horizon",
    "HorizonProfile",
    "__version__",
    "horizon_profile_dict",
]
