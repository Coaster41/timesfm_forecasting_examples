"""HDF5 storage for raw series and forecasts.

Everything is written as **fixed-shape numeric arrays**, one HDF5 group per
(dataset, freq) group. Ragged lengths are handled by NaN-padding to the group
maximum and storing an explicit length vector -- this keeps every dataset a
plain rectangular matrix, which both ``h5py`` (Python) and ``h5read`` (MATLAB)
read with no special handling. See matlab/load_example.m.

Layout
------
raw file (data/raw/series.h5)::

    /<group>/target     [n, L]   full series, NaN-padded on the right
    /<group>/length     [n]      true length of each series
    /<group>/series_id  [n]      global series ids
    /<group>/item_id    [n]      original ids (strings)
    attrs: dataset, domain, freq, horizon, hierarchical

forecast file (data/forecasts/forecasts.h5)::

    /quantile_levels        [Q]
    /<group>/series_id      [n]   original series id (repeated when a series has >1 window)
    /<group>/cutoff_offset  [n]   steps before the natural series end where the cutoff falls (0 = natural end)
    /<group>/context        [n, C]   context fed to the model, NaN-padded on the LEFT
    /<group>/ctx_length     [n]      true context length (last value is time T)
    /<group>/actuals        [n, H]   ground truth for T+1 .. T+H
    /<group>/point          [n, H]   point/mean forecast
    /<group>/quantiles      [n, Q, H]
    /<group>/lead_time      [H]      stored lead times (1..horizon, or a sparse
                                     subset when forecast.save_horizons is set)
    attrs: dataset, domain, freq, horizon, stride

Note: H here is the number of *stored* lead times (== len(lead_time)), which is
the full horizon unless forecast.save_horizons selects a subset. With
forecast.stride > 0 a series contributes several rows (one per rolling cutoff),
all sharing the same series_id and distinguished by cutoff_offset.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd

_STR = h5py.string_dtype(encoding="utf-8")


def _pad_right(arrays: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Stack 1-D arrays into [n, max_len], NaN-padding on the right."""
    n = len(arrays)
    width = max(a.shape[0] for a in arrays)
    out = np.full((n, width), np.nan, dtype=np.float32)
    lengths = np.zeros(n, dtype=np.int64)
    for i, a in enumerate(arrays):
        out[i, : a.shape[0]] = a
        lengths[i] = a.shape[0]
    return out, lengths


def _pad_left(arrays: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Stack 1-D arrays into [n, max_len], NaN-padding on the left (so the final
    column always corresponds to the most recent time step)."""
    n = len(arrays)
    width = max(a.shape[0] for a in arrays)
    out = np.full((n, width), np.nan, dtype=np.float32)
    lengths = np.zeros(n, dtype=np.int64)
    for i, a in enumerate(arrays):
        out[i, width - a.shape[0] :] = a
        lengths[i] = a.shape[0]
    return out, lengths


# --------------------------------------------------------------------------- raw

def save_raw(path, records, metadata: pd.DataFrame) -> None:
    """Write the raw series collection grouped by group_id, plus metadata.csv."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    by_group: dict[str, list] = {}
    for r in records:
        by_group.setdefault(r.group_id, []).append(r)

    with h5py.File(path, "w") as f:
        for gid, recs in by_group.items():
            g = f.create_group(gid)
            target, length = _pad_right([r.target for r in recs])
            g.create_dataset("target", data=target, compression="gzip")
            g.create_dataset("length", data=length)
            g.create_dataset("series_id", data=np.array([r.series_id for r in recs], dtype=np.int64))
            g.create_dataset("item_id", data=np.array([r.item_id for r in recs], dtype=object), dtype=_STR)
            r0 = recs[0]
            g.attrs.update(
                dataset=r0.dataset, domain=r0.domain, freq=r0.freq,
                horizon=r0.horizon, hierarchical=r0.hierarchical,
            )
    metadata.to_csv(path.with_name("metadata.csv"), index=False)


# ---------------------------------------------------------------------- forecasts

def save_forecasts(path, quantile_levels, group_results: dict) -> None:
    """Write forecast results. ``group_results[gid]`` is a dict with keys
    series_id, context, actuals, point, quantiles (already arrays)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("quantile_levels", data=np.asarray(quantile_levels, dtype=np.float64))
        for gid, res in group_results.items():
            g = f.create_group(gid)
            ctx, ctx_len = _pad_left(res["context"])
            H = res["quantiles"].shape[-1]
            g.create_dataset("series_id", data=np.asarray(res["series_id"], dtype=np.int64))
            if "cutoff_offset" in res:
                g.create_dataset("cutoff_offset", data=np.asarray(res["cutoff_offset"], dtype=np.int64))
            g.create_dataset("context", data=ctx, compression="gzip")
            g.create_dataset("ctx_length", data=ctx_len)
            g.create_dataset("actuals", data=np.asarray(res["actuals"], dtype=np.float32), compression="gzip")
            g.create_dataset("point", data=np.asarray(res["point"], dtype=np.float32), compression="gzip")
            g.create_dataset("quantiles", data=np.asarray(res["quantiles"], dtype=np.float32), compression="gzip")
            # lead_time may be a sparse subset of 1..horizon (forecast.save_horizons);
            # default to the contiguous grid for back-compatibility.
            lead_time = res.get("lead_time")
            if lead_time is None:
                lead_time = np.arange(1, H + 1, dtype=np.int64)
            g.create_dataset("lead_time", data=np.asarray(lead_time, dtype=np.int64))
            for k in ("dataset", "domain", "freq", "horizon", "stride"):
                if k in res:
                    g.attrs[k] = res[k]


def load_forecasts(path) -> dict:
    """Read forecasts back into a nested dict (mirrors the HDF5 layout)."""
    path = Path(path)
    out: dict = {"quantile_levels": None, "groups": {}}
    with h5py.File(path, "r") as f:
        out["quantile_levels"] = f["quantile_levels"][:]
        for gid in f:
            if gid == "quantile_levels":
                continue
            g = f[gid]
            n = g["series_id"].shape[0]
            out["groups"][gid] = {
                "series_id": g["series_id"][:],
                "cutoff_offset": g["cutoff_offset"][:] if "cutoff_offset" in g else np.zeros(n, dtype=np.int64),
                "context": g["context"][:],
                "ctx_length": g["ctx_length"][:],
                "actuals": g["actuals"][:],
                "point": g["point"][:],
                "quantiles": g["quantiles"][:],
                "lead_time": g["lead_time"][:],
                "attrs": dict(g.attrs),
            }
    return out


def load_raw(path, only=None) -> dict:
    """Read raw series back into a nested dict keyed by group_id.

    ``only`` optionally restricts the read to a subset of group ids (used by the
    multi-GPU workers so each process only loads its assigned groups)."""
    path = Path(path)
    only = set(only) if only is not None else None
    out: dict = {}
    with h5py.File(path, "r") as f:
        for gid in f:
            if only is not None and gid not in only:
                continue
            g = f[gid]
            out[gid] = {
                "target": g["target"][:],
                "length": g["length"][:],
                "series_id": g["series_id"][:],
                "item_id": [s.decode() if isinstance(s, bytes) else s for s in g["item_id"][:]],
                "attrs": dict(g.attrs),
            }
    return out
