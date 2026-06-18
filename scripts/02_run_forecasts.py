#!/usr/bin/env python
"""Stage 2: run TimesFM 2.5 quantile forecasts over the raw series.

    python scripts/02_run_forecasts.py [--config config/default.yaml] [--device cuda:6]
    python scripts/02_run_forecasts.py --devices cuda:6,cuda:7   # multi-GPU

Loads data/raw/series.h5, forecasts T+1 .. T+H for every series (H is the group
horizon), and writes quantiles + point forecasts + held-out actuals to
data/forecasts/forecasts.h5.

Window sampling (single random window vs a strided rolling origin), the per-group
forecast cap, and which lead times are stored are all controlled by the
``forecast:`` section of the config (stride / max_forecasts_per_group /
save_horizons). Multiple GPUs partition the groups, one worker process per device.
"""
import argparse

import _bootstrap  # noqa: F401

from timesfm_forecasting.config import load_config
from timesfm_forecasting.forecast import run_forecasts_multi
from timesfm_forecasting.storage import load_raw, save_forecasts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--device", default=None, help="override forecast.device, e.g. cuda:6 or cpu")
    ap.add_argument(
        "--devices",
        default=None,
        help="comma-separated GPUs for multi-GPU, e.g. cuda:6,cuda:7 "
        "(overrides --device and forecast.devices)",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.device:
        cfg.device = args.device

    # Resolve the device list: CLI --devices > config forecast.devices > single device.
    if args.devices:
        devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    elif cfg.devices:
        devices = list(cfg.devices)
    else:
        devices = [cfg.device]

    print(f"Loading raw series from {cfg.raw_file}")
    raw = load_raw(cfg.raw_file)
    total = sum(g["target"].shape[0] for g in raw.values())
    print(f"  {total} series across {len(raw)} groups")
    if cfg.stride > 0:
        print(f"  rolling origin: stride={cfg.stride}, "
              f"cap/group={cfg.max_forecasts_per_group}")
    if cfg.save_horizons:
        print(f"  saving lead times: {cfg.save_horizons}")

    print(f"Loading TimesFM 2.5 on {devices} ...")
    print("Forecasting:")
    group_results = run_forecasts_multi(cfg, raw, devices)

    save_forecasts(cfg.forecast_file, cfg.quantile_levels, group_results)
    print(f"\nWrote {cfg.forecast_file}")


if __name__ == "__main__":
    main()
