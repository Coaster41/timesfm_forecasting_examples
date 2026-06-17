"""Run TimesFM forecasts over a raw series collection.

For every series we split the (de-padded) target into a context window ending at
time ``T`` and a held-out horizon ``T+1 .. T+H``; the held-out window is the
ground truth used later for calibration. Forecasts are produced for the whole
horizon, so quantiles exist for every lead time ``t = T+1, T+2, ...`` -- the
advisor can subsample lead times afterwards if desired.
"""
from __future__ import annotations

import numpy as np

from .config import Config


def split_context_actuals(real: np.ndarray, horizon: int, context_length: int):
    """Split a de-padded 1-D series into (context, actuals).

    ``context`` is the last ``context_length`` values up to time T; ``actuals``
    is the following ``horizon`` values (ground truth)."""
    actuals = real[-horizon:]
    context = real[:-horizon][-context_length:]
    return context.astype(np.float32), actuals.astype(np.float32)


def run_forecasts(cfg: Config, raw: dict, model) -> dict:
    """Forecast every group in ``raw`` (the dict returned by storage.load_raw).

    Returns ``group_results`` ready for :func:`storage.save_forecasts`.
    """
    group_results: dict = {}
    for gid, grp in raw.items():
        target = grp["target"]
        length = grp["length"]
        horizon = int(grp["attrs"]["horizon"])

        contexts: list[np.ndarray] = []
        actuals: list[np.ndarray] = []
        for i in range(target.shape[0]):
            real = target[i, : int(length[i])]
            ctx, act = split_context_actuals(real, horizon, cfg.context_length)
            contexts.append(ctx)
            actuals.append(act)

        print(f"  [{gid}] forecasting {len(contexts)} series, horizon={horizon}")
        quantiles, point = model.predict_quantiles(
            contexts, horizon=horizon, batch_size=cfg.batch_size
        )

        group_results[gid] = {
            "series_id": np.asarray(grp["series_id"]),
            "context": contexts,
            "actuals": np.stack(actuals, axis=0),
            "point": point,
            "quantiles": quantiles,
            "dataset": grp["attrs"]["dataset"],
            "domain": grp["attrs"]["domain"],
            "freq": grp["attrs"]["freq"],
            "horizon": horizon,
        }
    return group_results
