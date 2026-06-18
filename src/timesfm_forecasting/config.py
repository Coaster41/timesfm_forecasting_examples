"""Configuration loading.

A thin wrapper over the YAML config that resolves relative paths against the
repository root, so scripts can be launched from anywhere.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Repo root = two levels up from this file (src/timesfm_forecasting/config.py).
REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class GroupSpec:
    """One (dataset, freq) group of related series."""

    dataset: str
    domain: str
    horizon: int
    freq: str | None = None
    min_length: int | None = None
    hierarchical: bool = False

    @property
    def group_id(self) -> str:
        """Stable identifier, also used as the HDF5 group name."""
        return self.dataset if self.freq is None else f"{self.dataset}__{self.freq}"


@dataclass
class Config:
    raw_file: Path
    forecast_file: Path
    results_dir: Path
    gifteval_test_dir: Path
    gifteval_pretrain_dir: Path

    min_length: int
    max_series_per_group: int
    max_total_series: int
    seed: int

    context_length: int
    quantile_levels: list[float]
    device: str
    batch_size: int
    max_windows_per_series: int

    groups: list[GroupSpec] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    def group_min_length(self, g: GroupSpec) -> int:
        return self.min_length if g.min_length is None else g.min_length


def _resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (REPO_ROOT / p)


def load_config(path: str | Path = "config/default.yaml") -> Config:
    path = _resolve(path)
    with open(path) as fh:
        raw = yaml.safe_load(fh)

    paths = raw["paths"]
    ds = raw["dataset"]
    fc = raw["forecast"]

    groups = [
        GroupSpec(
            dataset=g["dataset"],
            domain=g["domain"],
            horizon=int(g["horizon"]),
            freq=g.get("freq"),
            min_length=g.get("min_length"),
            hierarchical=bool(g.get("hierarchical", False)),
        )
        for g in raw["groups"]
    ]

    return Config(
        raw_file=_resolve(paths["raw_file"]),
        forecast_file=_resolve(paths["forecast_file"]),
        results_dir=_resolve(paths["results_dir"]),
        gifteval_test_dir=_resolve(paths["gifteval_test_dir"]),
        gifteval_pretrain_dir=_resolve(paths["gifteval_pretrain_dir"]),
        min_length=int(ds["min_length"]),
        max_series_per_group=int(ds["max_series_per_group"]),
        max_total_series=int(ds["max_total_series"]),
        seed=int(ds["seed"]),
        context_length=int(fc["context_length"]),
        quantile_levels=[float(q) for q in fc["quantile_levels"]],
        device=str(fc["device"]),
        batch_size=int(fc["batch_size"]),
        max_windows_per_series=int(fc.get("max_windows_per_series", 1)),
        groups=groups,
        raw=raw,
    )
