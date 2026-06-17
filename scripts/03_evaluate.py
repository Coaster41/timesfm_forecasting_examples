#!/usr/bin/env python
"""Stage 3: compute calibration / accuracy metrics from saved forecasts.

    python scripts/03_evaluate.py [--config config/default.yaml]

Reads data/forecasts/forecasts.h5 and writes tidy CSVs under results/metrics/:

    summary.csv             one row per group: wQL, calibration error, MAE
    coverage_by_level.csv   reliability-diagram data per group
    coverage_by_lead.csv    coverage vs lead time per group/level
    pinball_by_level.csv     pinball loss per group/level
    interval_coverage.csv   central-interval coverage per group
"""
import argparse

import pandas as pd

import _bootstrap  # noqa: F401

from timesfm_forecasting.config import load_config
from timesfm_forecasting.metrics import evaluate_group
from timesfm_forecasting.storage import load_forecasts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    data = load_forecasts(cfg.forecast_file)
    levels = data["quantile_levels"]

    summaries, cov_lvl, cov_lead, pin_lvl, ic = [], [], [], [], []
    for gid, group in data["groups"].items():
        res = evaluate_group(group, levels)
        s = {"group_id": gid, **group["attrs"], **res["summary"]}
        summaries.append(s)
        for name, store in [
            ("coverage_by_level", cov_lvl), ("coverage_by_lead", cov_lead),
            ("pinball_by_level", pin_lvl), ("interval_coverage", ic),
        ]:
            df = res[name].copy()
            df.insert(0, "group_id", gid)
            store.append(df)
        print(f"  [{gid}] wQL={s['wql']:.4f}  "
              f"calib_err={s['mean_abs_calibration_error']:.4f}  MAE={s['median_mae']:.4f}")

    out = cfg.results_dir / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(out / "summary.csv", index=False)
    pd.concat(cov_lvl).to_csv(out / "coverage_by_level.csv", index=False)
    pd.concat(cov_lead).to_csv(out / "coverage_by_lead.csv", index=False)
    pd.concat(pin_lvl).to_csv(out / "pinball_by_level.csv", index=False)
    pd.concat(ic).to_csv(out / "interval_coverage.csv", index=False)

    print(f"\nWrote metric CSVs to {out}")
    overall = pd.DataFrame(summaries)[["wql", "mean_abs_calibration_error", "median_mae"]].mean()
    print("\nMacro-average across groups:")
    print(overall.to_string())


if __name__ == "__main__":
    main()
