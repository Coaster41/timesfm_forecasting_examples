"""Run TimesFM forecasts over a raw series collection.

For every series we generate one or more forecast windows. A window is defined
by a cutoff offset: the number of steps *before* the natural series end at which
the forecast is made. Offset 0 is the natural end (same as before); positive
offsets shift the cutoff earlier so forecasts probe different parts of the series
and avoid fixed-time alignment (e.g. solar always starting at midnight).

For series longer than ``context_length + horizon``, up to ``max_windows_per_series``
windows are sampled at random cutoff positions, giving more calibration data and
better coverage of the temporal distribution without requiring more raw series.

Each window yields:
  context  – the last ``context_length`` values before the cutoff
  actuals  – the ``horizon`` values immediately after the cutoff (ground truth)
  cutoff_offset – how many steps the cutoff was shifted back from the series end

The held-out actuals are the ground truth used later for calibration. Quantiles
exist for every lead time ``t = 1, 2, ...`` so the advisor can subsample them.
"""
from __future__ import annotations

import numpy as np

from .config import Config


def generate_windows(
    real: np.ndarray,
    horizon: int,
    context_length: int,
    max_windows: int,
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Return up to ``max_windows`` (context, actuals, cutoff_offset) tuples.

    ``cutoff_offset`` is the number of steps the cutoff was shifted earlier than
    the natural series end. Offset 0 reproduces the old fixed-end behaviour.
    Windows are sampled at random offsets so that:
      - periodic datasets (e.g. solar) do not always start at the same time-of-day
      - long series contribute multiple calibration windows instead of one
    """
    n = len(real)
    # n_extra: how many extra steps we can shift the cutoff back from the natural end.
    # The earliest possible cutoff leaves exactly context_length values for context.
    n_extra = n - horizon - context_length

    if n_extra <= 0:
        # Series is tight — only one window possible at the natural end.
        actuals = real[-horizon:]
        context = real[:-horizon][-context_length:]
        return [(context.astype(np.float32), actuals.astype(np.float32), 0)]

    # Sample random offsets in [0, n_extra], without replacement.
    n_windows = min(max_windows, n_extra + 1)
    offsets = rng.choice(n_extra + 1, size=n_windows, replace=False)

    windows = []
    for offset in sorted(offsets):  # sort for deterministic ordering
        end = n - int(offset)           # one past the last actual
        actuals = real[end - horizon : end]
        context = real[end - horizon - context_length : end - horizon]
        windows.append((context.astype(np.float32), actuals.astype(np.float32), int(offset)))
    return windows


def run_forecasts(cfg: Config, raw: dict, model) -> dict:
    """Forecast every group in ``raw`` (the dict returned by storage.load_raw).

    Returns ``group_results`` ready for :func:`storage.save_forecasts`.
    Each original series may contribute multiple rows (windows); ``series_id``
    is repeated for each window so callers can join back to raw metadata.
    """
    rng = np.random.default_rng(cfg.seed)
    group_results: dict = {}

    for gid, grp in raw.items():
        target = grp["target"]
        length = grp["length"]
        horizon = int(grp["attrs"]["horizon"])

        contexts: list[np.ndarray] = []
        actuals_list: list[np.ndarray] = []
        series_ids: list[int] = []
        cutoff_offsets: list[int] = []

        for i in range(target.shape[0]):
            real = target[i, : int(length[i])]
            windows = generate_windows(
                real, horizon, cfg.context_length, cfg.max_windows_per_series, rng
            )
            orig_id = int(grp["series_id"][i])
            for ctx, act, offset in windows:
                contexts.append(ctx)
                actuals_list.append(act)
                series_ids.append(orig_id)
                cutoff_offsets.append(offset)

        n_orig = target.shape[0]
        n_windows = len(contexts)
        print(f"  [{gid}] {n_windows} windows from {n_orig} series, horizon={horizon}")

        quantiles, point = model.predict_quantiles(
            contexts, horizon=horizon, batch_size=cfg.batch_size
        )

        group_results[gid] = {
            "series_id": np.array(series_ids, dtype=np.int64),
            "cutoff_offset": np.array(cutoff_offsets, dtype=np.int64),
            "context": contexts,
            "actuals": np.stack(actuals_list, axis=0),
            "point": point,
            "quantiles": quantiles,
            "dataset": grp["attrs"]["dataset"],
            "domain": grp["attrs"]["domain"],
            "freq": grp["attrs"]["freq"],
            "horizon": horizon,
        }

    return group_results
