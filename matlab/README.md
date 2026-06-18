# MATLAB starter

A MATLAB port of the evaluation stage and the notebooks, for working with the
pipeline's HDF5 outputs entirely from MATLAB. The dataset and forecasts are
produced by the Python pipeline (`scripts/01_build_dataset.py`,
`scripts/02_run_forecasts.py`); everything here only **reads** those HDF5 files,
so no Python is needed to evaluate or visualise.

Requires base MATLAB only (`h5read`, `table`, `writetable`) — no toolboxes.

## Getting started

```matlab
cd matlab            % so the +tff package and scripts are on the path
% (or, from elsewhere:  addpath('/path/to/repo/matlab'))

evaluate                 % -> results/metrics/*.csv  (port of 03_evaluate.py)
explore_data             % notebook 01: groupings + example series
visualize_forecasts      % notebook 02: forecast fans + calibration diagnostics
stride_forecasts         % notebook 03: rolling-origin windows + sparse lead times
```

To point at a different forecast file (e.g. the long-horizon build):

```matlab
evaluate('../data/forecasts/forecasts_grouped_long.h5')
```

## What's here

```
matlab/
  evaluate.m              run all metrics, write results/metrics/*.csv
  explore_data.m          port of notebooks/01_explore_data.ipynb
  visualize_forecasts.m   port of notebooks/02_visualize_forecasts.ipynb
  stride_forecasts.m      port of notebooks/03_stride_forecasts.ipynb
  load_example.m          minimal single-group read + forecast-fan plot
  +tff/                   the package (call as tff.<name>)
    config.m              resolve file paths (defaults match config/default.yaml)
    load_forecasts.m      read forecasts.h5 into a struct array of groups
    load_raw.m            read series.h5 into a struct array of groups
    pinball.m             element-wise pinball loss
    coverage_by_level.m   reliability-diagram data (coverage per level)
    coverage_by_lead.m    coverage per (level, lead time); accepts a lead_time vector
    pinball_by_level.m    mean pinball loss per level
    interval_coverage.m   central-interval coverage
    pce.m                 Probabilistic Calibration Error
    cce.m                 Centered Calibration Error
    summary_metrics.m     wQL / PCE / CCE / median-MAE headline numbers
    evaluate_group.m      run every metric for one loaded group
```

The MATLAB metric functions are direct ports of `src/timesfm_forecasting/`; they
produce the same CSVs as `scripts/03_evaluate.py` (verified to match the Python
output to floating-point precision).

## Rolling-origin / strided forecasts

When stage 2 is run with `forecast.stride > 0`, each series spans several rows in
the HDF5 group that share `series_id` and differ by `cutoff_offset` (steps before
the natural series end). `tff.load_forecasts` already returns `cutoff_offset` and
the per-group `stride` attribute, so nothing special is needed to read these
files. `tff.coverage_by_lead` and `evaluate` now label coverage with the stored
`lead_time` values, so a sparse `save_horizons` grid (e.g. `[1 2 3 7 24 48]`)
shows the true lead times rather than positional `1..H`. Run `stride_forecasts`
to plot the overlapping rolling fans and the sparse lead-time grid.

## Array orientation

HDF5 is row-major and MATLAB is column-major, so `h5read` returns arrays with
dimensions reversed relative to Python (`load_example.m` works in that native
orientation). `tff.load_forecasts` / `tff.load_raw` **permute the arrays back to
the Python layout** so the loaded struct matches the README's shapes — actuals
are `[n, H]`, quantiles are `[n, Q, H]`, etc. The quantile levels and per-group
attributes (`dataset`, `domain`, `freq`, `horizon`) are read from the HDF5 file
itself, so the MATLAB side never parses the YAML config.
