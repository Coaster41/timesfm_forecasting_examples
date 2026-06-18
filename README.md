# TimesFM forecasting examples

Time-series data + **TimesFM 2.5** quantile forecasts, packaged for calibration
analysis. The pipeline selects a few thousand real-world series organised into
overlapping groups, forecasts every series, and stores everything as HDF5 that
is read natively from **both Python and MATLAB**.

The goal is a starting point: runnable scripts, a small Python package, and
notebooks for plotting and calibration metrics.

---

## What you get

* **~3,000 series** drawn from [GIFT-Eval](https://github.com/SalesforceAIResearch/gift-eval),
  organised into multiple, overlapping **groupings**:
  * `domain` (Energy, Transport, Nature, Sales, Econ/Fin) — coarse
  * `dataset` (electricity, solar, LOOP_SEATTLE, …) — mid; these are the
    "300 related, another 500 related" groups
  * `group_id = dataset__freq` — fine
  * a **hierarchical** group (`hierarchical_sales`) whose `item_id` encodes
    nested levels
* Most series are **long** (≥ 1000 observations; the hourly/sub-hourly ones run
  to tens of thousands).
* For each series: forecasts for **t = T+1, T+2, …, T+H** (the full horizon, so
  any subset of lead times can be analysed afterwards). Optionally a **rolling
  origin** (`stride`) re-forecasts every *s* steps, giving many windows per
  series; the stored lead-time grid can be **thinned** to a chosen subset
  (`save_horizons`) and the total per group **capped** (`max_forecasts_per_group`).
* Each forecast is **9 quantiles** (deciles 0.1 … 0.9; median at index 4) plus a
  point/mean forecast. *(TimesFM 2.5 emits 9 deciles natively, not 10 — see
  [Notes](#notes).)*
* **Calibration metrics**: reliability (coverage per quantile), coverage vs lead
  time, pinball loss, central-interval coverage, and a CRPS-like wQL summary.

## Layout

```
config/default.yaml        which datasets/groups, horizons, quantiles, paths
src/timesfm_forecasting/   the package
  config.py                load + resolve the YAML config
  data.py                  select & group GIFT-Eval series
  model.py                 TimesFM 2.5 quantile-forecast adapter
  forecast.py              context/horizon split + run forecasts
  storage.py               HDF5 read/write (MATLAB-friendly) + metadata.csv
  metrics.py               calibration / accuracy metrics
scripts/
  01_build_dataset.py      GIFT-Eval -> data/raw/series.h5 + metadata.csv
  02_run_forecasts.py      forecasts -> data/forecasts/forecasts.h5
  03_evaluate.py           metrics   -> results/metrics/*.csv
notebooks/
  01_explore_data.ipynb        groupings + example series
  02_visualize_forecasts.ipynb forecast fans + calibration diagnostics
  03_stride_forecasts.ipynb    rolling-origin windows + sparse lead times
matlab/                    MATLAB port (no Python needed to evaluate/visualise)
  evaluate.m               metrics -> results/metrics/*.csv (port of 03_evaluate)
  explore_data.m           port of notebook 01
  visualize_forecasts.m    port of notebook 02
  stride_forecasts.m       port of notebook 03 (rolling-origin forecasts)
  load_example.m           minimal single-group read + forecast-fan plot
  +tff/                    the package (load_forecasts, metrics, …)
slurm/run_forecasts.sh     multi-GPU stage-2 batch job (markov-2)
data/, results/            generated outputs (gitignored)
```

## Setup

```bash
source /srv/disk00/ctadler/uni2ts/venv/bin/activate
pip install h5py          # the only dependency this project adds to that venv
```

`torch`, `timesfm`, `datasets`, `pandas`, `matplotlib`, etc. are already in the
uni2ts venv. See `requirements.txt`.

## Run the pipeline

```bash
# 1. Build the grouped dataset (reads GIFT-Eval, writes data/raw/series.h5)
python scripts/01_build_dataset.py

# 2. Forecast with TimesFM 2.5 (pick a free GPU; nvidia-smi to check)
python scripts/02_run_forecasts.py --device cuda:6

# 3. Compute calibration metrics -> results/metrics/*.csv
python scripts/03_evaluate.py
```

Then open the notebooks (`jupyter lab`) to visualise forecasts and calibration.

**Quick test** without forecasting all ~3k series:

```bash
python scripts/01_build_dataset.py --max-per-group 5   # 5 series/group
python scripts/02_run_forecasts.py --device cuda:6
python scripts/03_evaluate.py
```

Everything is driven by `config/default.yaml` — add/remove groups, change
horizons, the quantile grid, the context length, or the device there.

## Rolling-origin forecasts, caps & sparse lead times

By default each series yields up to `max_windows_per_series` **random** windows.
The `forecast:` block can instead sweep a **rolling origin** and trim the output:

```yaml
forecast:
  stride: 0                 # 0 = original random windows.
                            # >0 = forecast every `stride` steps (rolling origin):
                            #      a series of length context+horizon+K gives ~K/stride
                            #      windows (stride 1 densest, larger strides thinner).
  max_forecasts_per_group: null  # cap total windows per group (rolling can balloon);
                                 # excess windows are RANDOMLY subsampled. null = no cap.
  max_forecasts_per_context: null  # per-series cap, used only when *_per_group is null:
                                   # keep the FIRST N windows of each series (offset 0,
                                   # stride, 2*stride, ...) -- deterministic, not random.
                                   # If both caps are set, *_per_group wins (with a warning).
  save_horizons: null       # null = store the full 1..horizon grid.
                            # a sparse list, e.g. [1,2,3,4,5,6,7,24,48], stores only
                            # those lead times (values past a group's horizon are
                            # ignored); the model still predicts the full horizon.
```

With `stride > 0` a series contributes several rows that share its `series_id`
and differ by `cutoff_offset` (steps before the natural series end). `stride` is
saved as a per-group HDF5 attribute, and `lead_time` holds the (possibly sparse)
stored leads. Window sampling is seeded **per group**, so a group's output is
identical whether it runs on one GPU or is sharded across several.
`notebooks/03_stride_forecasts.ipynb` (and `matlab/stride_forecasts.m`) visualise
the rolling windows and the sparse lead-time grid.

## Multiple GPUs (and Slurm)

Stage 2 can spread the groups across GPUs — one worker process per device, each
with its own TimesFM:

```bash
# Comma-separated devices; the groups are partitioned (balanced by series count).
python scripts/02_run_forecasts.py --devices cuda:6,cuda:7
```

or set `forecast.devices: [cuda:6, cuda:7]` in the config. A Slurm batch script
runs the multi-GPU stage on **markov-2** (where `/srv/disk00` is local):

```bash
sbatch slurm/run_forecasts.sh
# override the device list / config:
DEVICES=cuda:0,cuda:1 CONFIG=config/default.yaml sbatch slurm/run_forecasts.sh
```

Inside a Slurm allocation the visible GPUs are renumbered to `cuda:0 …`, which is
why the script's default device list uses `cuda:0,cuda:1`. It is a single task
(one Python process that spawns the per-GPU workers itself), not an `srun`
multi-task launch.

## Data format (HDF5, read from Python *and* MATLAB)

All outputs are HDF5 with one group per `(dataset, freq)`. Arrays are fixed-shape
(ragged lengths are NaN-padded with an explicit `length`/`ctx_length` vector), so
they read with plain `h5py` (Python) or `h5read` (MATLAB, no toolbox needed).

`data/forecasts/forecasts.h5`:

| path                     | shape (Python) | meaning                                   |
|--------------------------|----------------|-------------------------------------------|
| `/quantile_levels`       | `[Q]`          | 0.1 … 0.9                                 |
| `/<group>/series_id`     | `[n]`          | global series ids (repeated per window)   |
| `/<group>/cutoff_offset` | `[n]`          | steps before the natural end (0 = end)    |
| `/<group>/context`       | `[n, C]`       | model input, NaN-padded on left           |
| `/<group>/actuals`       | `[n, H]`       | ground truth at the stored lead times     |
| `/<group>/point`         | `[n, H]`       | point/mean forecast                       |
| `/<group>/quantiles`     | `[n, Q, H]`    | quantile forecasts                        |
| `/<group>/lead_time`     | `[H]`          | stored lead times (1…H, or a sparse subset)|

`H` is the number of *stored* lead times (`= len(lead_time)`): the full horizon
unless `save_horizons` selects a subset. With `stride > 0` a series spans several
rows sharing `series_id`, told apart by `cutoff_offset`. Each group also carries a
`stride` HDF5 attribute alongside `dataset`/`domain`/`freq`/`horizon`.

`data/raw/series.h5` holds the full input series (`/<group>/target [n, L]` +
`length [n]`), and `data/raw/metadata.csv` is the series-level grouping table —
the index for slicing the data multiple ways. (MATLAB `h5read` returns
dimensions reversed vs Python because of row/column-major order.)

### Using it from MATLAB

The `matlab/` folder is a self-contained port that reads these HDF5 files and
reproduces the evaluation stage and the notebooks — no Python required once the
forecasts exist. Base MATLAB only (no toolboxes):

```matlab
cd matlab
evaluate              % metrics -> results/metrics/*.csv (same output as 03_evaluate.py)
explore_data          % groupings + example series      (notebook 01)
visualize_forecasts   % forecast fans + calibration      (notebook 02)
stride_forecasts      % rolling-origin windows + sparse lead times (notebook 03)
```

See `matlab/README.md` for details. `matlab/load_example.m` remains a minimal
single-group read in the native (reversed) orientation; `tff.load_forecasts`
permutes arrays back to the Python layout shown above.

## Notes

* **9 vs 10 quantiles.** TimesFM 2.5 produces 9 deciles (0.1 … 0.9) plus a
  separate mean/point forecast, which we store in `point`. If exactly 10 columns
  are wanted, `point` can be treated as the mean alongside the 9 deciles.
* **TimesFM batching gotcha (handled).** TimesFM left-pads inputs to the
  compiled `max_context`; series much shorter than that pad heavily and come
  back as NaN. `model.py` buckets inputs by length and compiles `max_context`
  per bucket, so variable-length groups (e.g. `m4_hourly`) forecast correctly.
* **Adding datasets.** New datasets should be downloaded under
  `/srv/disk00/ctadler/uni2ts/datasets`. If they are HuggingFace `datasets`
  arrow folders with `item_id/start/freq/target` fields, just add a group entry
  to `config/default.yaml`. Other formats need a small loader in `data.py`.
* **Reference code** this was built from lives in `uni2ts` and `gift-eval`
  (TimesFM 2.5 adapter, forecast visualisation, evaluation worker).
