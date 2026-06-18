"""Run TimesFM forecasts over a raw series collection.

For every series we generate one or more forecast windows. A window is defined
by a cutoff offset: the number of steps *before* the natural series end at which
the forecast is made. Offset 0 is the natural end (same as before); positive
offsets shift the cutoff earlier so forecasts probe different parts of the series
and avoid fixed-time alignment (e.g. solar always starting at midnight).

Two window-sampling modes (selected by ``forecast.stride`` in the config):

* ``stride = 0`` (default): for series longer than ``context_length + horizon``,
  up to ``max_windows_per_series`` windows are sampled at *random* cutoff
  positions. This is the original behaviour.
* ``stride > 0``: a *rolling origin* -- a window is made every ``stride`` steps,
  giving dense, regularly-spaced forecasts. A series of length
  ``context+horizon+K`` yields ~``K/stride`` windows. This balloons quickly, so
  ``max_forecasts_per_group`` caps the total per group (excess windows are
  subsampled).

Each window yields:
  context  – the last ``context_length`` values before the cutoff
  actuals  – the ``horizon`` values immediately after the cutoff (ground truth)
  cutoff_offset – how many steps the cutoff was shifted back from the series end

The held-out actuals are the ground truth used later for calibration. The model
forecasts every lead time ``t = 1 .. horizon``; only the lead times in
``forecast.save_horizons`` (all of them by default) are stored.
"""
from __future__ import annotations

import hashlib

import numpy as np

from .config import Config


def _group_rng(seed: int, gid: str) -> np.random.Generator:
    """A per-group RNG seeded from ``seed`` and the group id.

    Making randomness depend only on (seed, group) -- not on how many groups ran
    before -- means strided subsampling and random-window selection are identical
    whether a group is forecast on one GPU or sharded across several."""
    h = int.from_bytes(hashlib.blake2b(gid.encode(), digest_size=8).digest(), "little")
    return np.random.default_rng(np.random.SeedSequence([int(seed), h]))


def generate_windows(
    real: np.ndarray,
    horizon: int,
    context_length: int,
    max_windows: int,
    stride: int,
    rng: np.random.Generator,
) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Return a list of ``(context, actuals, cutoff_offset)`` tuples for one series.

    ``cutoff_offset`` is the number of steps the cutoff was shifted earlier than
    the natural series end. Offset 0 reproduces the fixed-end behaviour.

    * ``stride <= 0``: sample up to ``max_windows`` random offsets (so periodic
      datasets do not always align to the same time-of-day, and long series
      contribute several calibration windows).
    * ``stride > 0``: a rolling origin -- offsets ``0, stride, 2*stride, ...`` up
      to the earliest valid cutoff, i.e. one forecast every ``stride`` steps.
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

    if stride and stride > 0:
        # Rolling origin: a window every `stride` steps. Offset 0 is the most
        # recent cutoff; the densest case (stride 1) gives n_extra + 1 windows.
        offsets = list(range(0, n_extra + 1, stride))
    else:
        # Sample random offsets in [0, n_extra], without replacement.
        n_windows = min(max_windows, n_extra + 1)
        offsets = sorted(int(o) for o in rng.choice(n_extra + 1, size=n_windows, replace=False))

    windows = []
    for offset in offsets:  # ascending offsets -> deterministic ordering
        end = n - int(offset)           # one past the last actual
        actuals = real[end - horizon : end]
        context = real[end - horizon - context_length : end - horizon]
        windows.append((context.astype(np.float32), actuals.astype(np.float32), int(offset)))
    return windows


def _forecast_group(cfg: Config, gid: str, grp: dict, model) -> dict:
    """Build windows for one group, run TimesFM, and assemble the result dict.

    Applies the per-group cap (``max_forecasts_per_group``) and stores only the
    lead times in ``cfg.save_horizons`` (all by default)."""
    rng = _group_rng(cfg.seed, gid)
    target = grp["target"]
    length = grp["length"]
    horizon = int(grp["attrs"]["horizon"])

    contexts: list[np.ndarray] = []
    actuals_list: list[np.ndarray] = []
    series_ids: list[int] = []
    cutoff_offsets: list[int] = []

    # Per-context (per-series) cap: keep the FIRST N windows of each series
    # (deterministic -- offset 0, stride, 2*stride, ...). Only active when there
    # is no group-level cap; the group cap (random subsample) takes precedence.
    per_ctx = cfg.max_forecasts_per_context if cfg.max_forecasts_per_group is None else None

    for i in range(target.shape[0]):
        real = target[i, : int(length[i])]
        windows = generate_windows(
            real, horizon, cfg.context_length, cfg.max_windows_per_series, cfg.stride, rng
        )
        if per_ctx is not None and len(windows) > per_ctx:
            windows = windows[:per_ctx]
        orig_id = int(grp["series_id"][i])
        for ctx, act, offset in windows:
            contexts.append(ctx)
            actuals_list.append(act)
            series_ids.append(orig_id)
            cutoff_offsets.append(offset)

    n_orig = target.shape[0]
    n_windows = len(contexts)

    # Cap the total windows per group: strided sampling can balloon, so subsample
    # (without replacement) down to max_forecasts_per_group when set.
    cap = cfg.max_forecasts_per_group
    if cap is not None and n_windows > cap:
        keep = np.sort(rng.choice(n_windows, size=cap, replace=False))
        contexts = [contexts[k] for k in keep]
        actuals_list = [actuals_list[k] for k in keep]
        series_ids = [series_ids[k] for k in keep]
        cutoff_offsets = [cutoff_offsets[k] for k in keep]
        print(f"  [{gid}] {n_windows} windows from {n_orig} series "
              f"-> capped to {cap}, horizon={horizon}")
    else:
        note = f", <={per_ctx}/context" if per_ctx is not None else ""
        print(f"  [{gid}] {n_windows} windows from {n_orig} series{note}, horizon={horizon}")

    quantiles, point = model.predict_quantiles(
        contexts, horizon=horizon, batch_size=cfg.batch_size
    )
    actuals = np.stack(actuals_list, axis=0)

    # Subset the stored lead times. The model predicted the full 1..horizon grid;
    # keep only the requested lead times (all by default).
    lead_times = cfg.saved_lead_times(horizon)
    if lead_times != list(range(1, horizon + 1)):
        idx = np.asarray([lt - 1 for lt in lead_times], dtype=np.int64)
        quantiles = quantiles[:, :, idx]
        point = point[:, idx]
        actuals = actuals[:, idx]

    return {
        "series_id": np.array(series_ids, dtype=np.int64),
        "cutoff_offset": np.array(cutoff_offsets, dtype=np.int64),
        "context": contexts,
        "actuals": actuals,
        "point": point,
        "quantiles": quantiles,
        "lead_time": np.asarray(lead_times, dtype=np.int64),
        "dataset": grp["attrs"]["dataset"],
        "domain": grp["attrs"]["domain"],
        "freq": grp["attrs"]["freq"],
        "horizon": horizon,
        "stride": int(cfg.stride),
    }


def run_forecasts(cfg: Config, raw: dict, model) -> dict:
    """Forecast every group in ``raw`` (the dict returned by storage.load_raw).

    Returns ``group_results`` ready for :func:`storage.save_forecasts`.
    Each original series may contribute multiple rows (windows); ``series_id``
    is repeated for each window so callers can join back to raw metadata.
    """
    group_results: dict = {}
    for gid, grp in raw.items():
        group_results[gid] = _forecast_group(cfg, gid, grp, model)
    return group_results


# --------------------------------------------------------------- multi-GPU

def _estimate_group_windows(cfg: Config, grp: dict) -> int:
    """Estimate how many forecast windows (rows) a group produces.

    This mirrors :func:`generate_windows` + the per-context / per-group caps, so
    it reflects actual GPU work rather than series count: with ``stride > 0`` a
    long series yields many windows while a short one yields a single window, and
    a group with thousands of *short* series (e.g. m4) can be far lighter than a
    group with a few hundred *long* ones (e.g. electricity)."""
    horizon = int(grp["attrs"]["horizon"])
    per_ctx = cfg.max_forecasts_per_context if cfg.max_forecasts_per_group is None else None
    total = 0
    for L in grp["length"]:
        n_extra = int(L) - horizon - cfg.context_length
        if n_extra <= 0:
            w = 1
        elif cfg.stride and cfg.stride > 0:
            w = len(range(0, n_extra + 1, cfg.stride))
        else:
            w = min(cfg.max_windows_per_series, n_extra + 1)
        if per_ctx is not None:
            w = min(w, per_ctx)
        total += w
    if cfg.max_forecasts_per_group is not None:
        total = min(total, cfg.max_forecasts_per_group)
    return total


def _balanced_partition(cfg: Config, raw: dict, n_shards: int) -> list[list[str]]:
    """Split group ids across ``n_shards`` shards, balancing by estimated window
    count (greedy longest-processing-time). Groups are kept whole so each shard's
    model only compiles for the lengths/horizons it actually sees."""
    sizes = sorted(
        ((_estimate_group_windows(cfg, g), gid) for gid, g in raw.items()),
        reverse=True,
    )
    shards: list[list[str]] = [[] for _ in range(n_shards)]
    loads = [0] * n_shards
    for n, gid in sizes:
        j = int(np.argmin(loads))
        shards[j].append(gid)
        loads[j] += n
    return [s for s in shards if s]


def _worker(cfg: Config, gids: list[str], device: str) -> dict:
    """Process-pool entry point: load TimesFM on ``device`` and forecast ``gids``.

    Reloads only the assigned groups from the raw HDF5 (instead of pickling large
    arrays through the pool) and returns a ``group_results`` sub-dict."""
    from .model import TimesFM25
    from .storage import load_raw

    raw = load_raw(cfg.raw_file, only=gids)
    model = TimesFM25(
        quantile_levels=cfg.quantile_levels,
        context_length=cfg.context_length,
        device=device,
    )
    out: dict = {}
    for gid in gids:
        out[gid] = _forecast_group(cfg, gid, raw[gid], model)
    return out


def run_forecasts_multi(cfg: Config, raw: dict, devices: list[str]) -> dict:
    """Multi-GPU variant: partition groups across ``devices`` and forecast each
    shard in its own process (one TimesFM per device).

    Falls back to single-device :func:`run_forecasts` when only one device is
    given. Returns the same ``group_results`` dict, restored to ``raw``'s order.
    """
    import multiprocessing as mp

    if len(devices) <= 1:
        from .model import TimesFM25

        model = TimesFM25(
            quantile_levels=cfg.quantile_levels,
            context_length=cfg.context_length,
            device=devices[0] if devices else cfg.device,
        )
        return run_forecasts(cfg, raw, model)

    shards = _balanced_partition(cfg, raw, len(devices))
    print(f"Multi-GPU: {len(shards)} shards across {devices}")
    for dev, gids in zip(devices, shards):
        load = sum(_estimate_group_windows(cfg, raw[g]) for g in gids)
        print(f"  {dev}: ~{load} windows  {gids}")

    ctx = mp.get_context("spawn")
    merged: dict = {}
    with ctx.Pool(processes=len(shards)) as pool:
        async_results = [
            pool.apply_async(_worker, (cfg, gids, dev))
            for dev, gids in zip(devices, shards)
        ]
        for ar in async_results:
            merged.update(ar.get())

    # Restore the original group order from raw for stable output.
    return {gid: merged[gid] for gid in raw if gid in merged}
