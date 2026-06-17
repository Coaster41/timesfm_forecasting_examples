#!/usr/bin/env python
"""Stage 1: select grouped time series and write them to HDF5.

    python scripts/01_build_dataset.py [--config config/default.yaml] [--limit N]

Reads the GIFT-Eval datasets named in the config, filters by length, caps the
per-group / total counts, and writes:

    data/raw/series.h5     fixed-shape series matrices, one HDF5 group per group
    data/raw/metadata.csv  series-level grouping table (the index for slicing)
"""
import argparse

import _bootstrap  # noqa: F401

from timesfm_forecasting.config import load_config
from timesfm_forecasting.data import build_collection, metadata_frame
from timesfm_forecasting.storage import save_raw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--limit", type=int, default=None,
                    help="override max_total_series (handy for a quick test)")
    ap.add_argument("--max-per-group", type=int, default=None,
                    help="override max_series_per_group (handy for a quick test)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.limit is not None:
        cfg.max_total_series = args.limit
    if args.max_per_group is not None:
        cfg.max_series_per_group = args.max_per_group

    print("Building collection from groups:")
    for g in cfg.groups:
        print(f"  - {g.group_id:32s} domain={g.domain:10s} horizon={g.horizon}")

    records = build_collection(cfg)
    meta = metadata_frame(records)

    print(f"\nSelected {len(records)} series across {meta['group_id'].nunique()} groups, "
          f"{meta['domain'].nunique()} domains.")
    print(meta.groupby(["domain", "group_id"]).size().to_string())

    save_raw(cfg.raw_file, records, meta)
    print(f"\nWrote {cfg.raw_file}")
    print(f"Wrote {cfg.raw_file.with_name('metadata.csv')}")


if __name__ == "__main__":
    main()
