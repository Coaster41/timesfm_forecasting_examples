"""Dataset construction.

Loads GIFT-Eval series (HuggingFace ``datasets`` arrow folders), filters them by
length, and assembles a flat collection of series tagged with their groupings
(domain / dataset / freq, plus an optional parsed hierarchy). Each GIFT-Eval
dataset is a self-contained group of related series -- e.g. the 370 electricity
meters, or the products in ``hierarchical_sales``.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import Config, GroupSpec


@dataclass
class SeriesRecord:
    """A single time series plus everything needed to group and forecast it."""

    series_id: int          # global, contiguous id (0..N-1)
    item_id: str            # original id from the source dataset
    group_id: str           # dataset__freq
    dataset: str
    domain: str
    freq: str
    horizon: int
    hierarchical: bool
    start: str              # ISO timestamp of the first observation
    target: np.ndarray      # full 1-D series (NaNs preserved)

    @property
    def n_obs(self) -> int:
        return int(self.target.shape[0])

    @property
    def n_missing(self) -> int:
        return int(np.isnan(self.target).sum())


def _dataset_path(cfg: Config, g: GroupSpec) -> str:
    base = os.path.join(str(cfg.gifteval_test_dir), g.dataset)
    return base if g.freq is None else os.path.join(base, g.freq)


def parse_hierarchy(item_id: str) -> list[str]:
    """Best-effort split of an ``item_id`` into nested hierarchy levels.

    Many hierarchical datasets encode levels in the id with a delimiter
    (``store_1/dept_3/item_7`` or ``A-B-C``). We split on the most common
    delimiter found; callers only need this for hierarchical groups.
    """
    for sep in ("/", "|", "::", "-", "_"):
        if sep in item_id:
            return [p for p in item_id.split(sep) if p]
    return [item_id]


def load_group(cfg: Config, g: GroupSpec, start_id: int) -> list[SeriesRecord]:
    """Load and filter the series for one group. ``start_id`` is the global id
    to assign to the first kept series."""
    from datasets import load_from_disk

    ds = load_from_disk(_dataset_path(cfg, g))
    min_len = cfg.group_min_length(g)
    # A series must be long enough to leave a usable context after the holdout.
    required = max(min_len, g.horizon + 64)

    rng = np.random.default_rng(cfg.seed)
    order = rng.permutation(len(ds))  # deterministic shuffle before capping

    records: list[SeriesRecord] = []
    next_id = start_id
    for idx in order:
        ex = ds[int(idx)]
        target = np.asarray(ex["target"], dtype=np.float32)
        if target.ndim != 1:  # skip multivariate; this pipeline is univariate
            continue
        if target.shape[0] < required:
            continue
        start = ex.get("start")
        records.append(
            SeriesRecord(
                series_id=next_id,
                item_id=str(ex.get("item_id", f"{g.group_id}_{idx}")),
                group_id=g.group_id,
                dataset=g.dataset,
                domain=g.domain,
                freq=str(ex.get("freq", g.freq or "")),
                horizon=g.horizon,
                hierarchical=g.hierarchical,
                start="" if start is None else str(start),
                target=target,
            )
        )
        next_id += 1
        if len(records) >= cfg.max_series_per_group:
            break
    return records


def build_collection(cfg: Config) -> list[SeriesRecord]:
    """Assemble the full, globally-id'd collection across all groups."""
    records: list[SeriesRecord] = []
    for g in cfg.groups:
        if len(records) >= cfg.max_total_series:
            break
        group_records = load_group(cfg, g, start_id=len(records))
        room = cfg.max_total_series - len(records)
        records.extend(group_records[:room])
    return records


def metadata_frame(records: list[SeriesRecord]) -> pd.DataFrame:
    """Series-level metadata table -- the index for slicing the data."""
    rows = []
    for r in records:
        levels = parse_hierarchy(r.item_id) if r.hierarchical else []
        rows.append(
            {
                "series_id": r.series_id,
                "item_id": r.item_id,
                "group_id": r.group_id,
                "dataset": r.dataset,
                "domain": r.domain,
                "freq": r.freq,
                "horizon": r.horizon,
                "n_obs": r.n_obs,
                "n_missing": r.n_missing,
                "hierarchical": r.hierarchical,
                "hierarchy_depth": len(levels),
                "hierarchy": "/".join(levels),
                "start": r.start,
            }
        )
    return pd.DataFrame(rows)
