#!/usr/bin/env python
"""Stage 2: run TimesFM 2.5 quantile forecasts over the raw series.

    python scripts/02_run_forecasts.py [--config config/default.yaml] [--device cuda:6]

Loads data/raw/series.h5, forecasts T+1 .. T+H for every series (H is the group
horizon), and writes quantiles + point forecasts + held-out actuals to
data/forecasts/forecasts.h5.
"""
import argparse

import _bootstrap  # noqa: F401

from timesfm_forecasting.config import load_config
from timesfm_forecasting.forecast import run_forecasts
from timesfm_forecasting.model import TimesFM25
from timesfm_forecasting.storage import load_raw, save_forecasts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--device", default=None, help="override forecast.device, e.g. cuda:6 or cpu")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.device:
        cfg.device = args.device

    print(f"Loading raw series from {cfg.raw_file}")
    raw = load_raw(cfg.raw_file)
    total = sum(g["target"].shape[0] for g in raw.values())
    print(f"  {total} series across {len(raw)} groups")

    print(f"Loading TimesFM 2.5 on {cfg.device} ...")
    model = TimesFM25(
        quantile_levels=cfg.quantile_levels,
        context_length=cfg.context_length,
        device=cfg.device,
    )

    print("Forecasting:")
    group_results = run_forecasts(cfg, raw, model)

    save_forecasts(cfg.forecast_file, cfg.quantile_levels, group_results)
    print(f"\nWrote {cfg.forecast_file}")


if __name__ == "__main__":
    main()
