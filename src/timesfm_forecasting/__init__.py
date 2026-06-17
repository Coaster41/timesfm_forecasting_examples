"""TimesFM forecasting examples: build grouped time-series datasets, run
TimesFM 2.5 quantile forecasts, store them in MATLAB/Python-friendly HDF5, and
compute calibration metrics.

The package is intentionally light to import; heavy backends (torch, timesfm)
are imported lazily inside :mod:`timesfm_forecasting.model`.
"""

from .config import Config, load_config

__all__ = ["Config", "load_config"]
