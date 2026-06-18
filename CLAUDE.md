# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Purpose

Generate TimesFM 2.5 quantile forecasts over a few thousand grouped real-world
time series and analyse their **calibration**. Outputs are stored as HDF5 so the
advisor can read them from both Python and MATLAB. The repo is a starting
scaffold, not a finished product — favour clarity and runnable examples.

## Environment

Always run inside the existing uni2ts venv (do **not** create a new one):

```bash
source /srv/disk00/ctadler/uni2ts/venv/bin/activate
```

It provides torch (cu121, 8× GPUs), `timesfm` (2.5), `datasets`, pandas,
pyarrow, matplotlib, scipy, pyyaml, jupyter. The only package this repo added is
`h5py`. Pick a free GPU with `nvidia-smi` and pass it as `--device cuda:N`
(GPUs 6–7 were free during setup; 0–5 were heavily used).

## Commands

```bash
# Full pipeline (each stage reads config/default.yaml)
python scripts/01_build_dataset.py                      # GIFT-Eval -> data/raw/series.h5 + metadata.csv
python scripts/02_run_forecasts.py --device cuda:6      # -> data/forecasts/forecasts.h5
python scripts/02_run_forecasts.py --devices cuda:6,cuda:7   # multi-GPU (one worker/GPU)
sbatch slurm/run_forecasts.sh                           # multi-GPU stage 2 on markov-2
python scripts/03_evaluate.py                           # -> results/metrics/*.csv

# Fast smoke test (few series per group)
python scripts/01_build_dataset.py --max-per-group 5
python scripts/02_run_forecasts.py --device cuda:6
python scripts/03_evaluate.py

# Notebooks are generated from a script (guarantees valid JSON); regenerate after editing:
python notebooks/_make_notebooks.py
# Execute headless to verify they run:
jupyter nbconvert --to notebook --execute --inplace notebooks/02_visualize_forecasts.ipynb
# Notebook 03 visualises strided runs; point it at a stride>0 forecast file:
TFF_FORECAST_FILE=data/forecasts/forecasts.h5 \
  jupyter nbconvert --to notebook --execute --inplace notebooks/03_stride_forecasts.ipynb
```

There is no test suite or linter; verification is by running the pipeline / the
smoke test and executing the notebooks headless.

## Architecture

Three-stage pipeline, all driven by `config/default.yaml`. Each stage persists
to HDF5 and the next stage reads it back — stages are decoupled and rerunnable.

1. **Build** (`data.py` → `storage.save_raw`): selects GIFT-Eval series per
   `groups:` entry, filters by length, assigns a contiguous global `series_id`,
   writes `data/raw/series.h5` + `metadata.csv`.
2. **Forecast** (`forecast.py` + `model.py` → `storage.save_forecasts`): splits
   each series into context (up to `context_length`) and a held-out horizon,
   runs TimesFM, writes quantiles + point + actuals to
   `data/forecasts/forecasts.h5`. Windows are either a few **random** cutoffs
   (`stride: 0`) or a **rolling origin** every `stride` steps; the total per
   group is capped by `max_forecasts_per_group` and the stored lead times thinned
   by `save_horizons`. Runs on one GPU or many (`--devices` / `forecast.devices`).
3. **Evaluate** (`metrics.py`): calibration/accuracy metrics → `results/metrics/`.

`src/timesfm_forecasting/` is the package; scripts add `src/` to the path via
`scripts/_bootstrap.py` (no install needed). Notebooks do the same inline.

### Key concepts

- **Groupings.** The dataset's structure comes from `config/default.yaml`
  `groups:`. Each entry is one `(dataset, freq)` group with a `domain` and
  `horizon`. `GroupSpec.group_id = dataset__freq` is the HDF5 group name.
  `metadata.csv` records domain / dataset / freq / hierarchy so the data can be
  sliced multiple ways. Series within a group are "related" (same source).
- **HDF5 layout.** One HDF5 group per `group_id`. Everything is **fixed-shape**
  numeric arrays; ragged lengths are NaN-padded with an explicit `length` /
  `ctx_length` vector. This is deliberate so MATLAB `h5read` works with no
  toolboxes (see `matlab/load_example.m`). Quantile array is `[n, Q, H]`.
- **Quantiles.** TimesFM 2.5 emits 9 deciles (0.1…0.9, median at index 4) plus a
  separate mean/point forecast stored in `point`. `DEFAULT_QUANTILE_LEVELS` in
  `model.py` and `quantile_levels` in the config must stay aligned with the
  model's output (cols 1:10 of `full_preds`; col 0 is the point).
- **Rolling windows & strides.** `forecast.stride` selects window sampling:
  `0` = up to `max_windows_per_series` random cutoffs (original); `>0` = a
  forecast every `stride` steps. A windowed series writes multiple rows sharing
  `series_id`, distinguished by `cutoff_offset`. `max_forecasts_per_group` caps
  the row count (excess **randomly** subsampled); `max_forecasts_per_context`
  instead caps each series to its **first N** windows (deterministic) and only
  applies when `*_per_group` is null (both set → warning, group cap wins);
  `save_horizons` stores only a subset of lead times so `lead_time`/`H` can be
  sparse. Sampling is seeded **per group** (`forecast._group_rng`) so output is
  identical regardless of GPU sharding.
- **Multi-GPU.** `run_forecasts_multi` partitions whole groups across `devices`
  (balanced by series count) and forecasts each shard in its own spawn process
  (one TimesFM per GPU). `slurm/run_forecasts.sh` runs it on **markov-2** (the
  only node where `/srv/disk00` is local); GPUs inside a Slurm allocation are
  renumbered to `cuda:0…`. It is one task that spawns the workers, not `srun`.

### TimesFM gotcha (already handled — do not regress)

`model.py` (`TimesFM25.predict_quantiles`) **buckets contexts by exact length and
compiles `max_context` per bucket**. TimesFM left-pads every input to the
compiled `max_context` with zeros; a series much shorter than `max_context` is
heavily padded and comes back as **NaN**. Batching mixed-length contexts (e.g.
`m4_hourly`, or any `*_with_missing` dataset) therefore corrupts the short
series unless each length is compiled to its own `max_context`. Uniform-length
groups form a single bucket (the common, fast case). The TimesFM construction
mirrors `uni2ts/.../models/timesfm25.py` (manual `load_checkpoint`, not
`from_pretrained`, because newer huggingface_hub leaks kwargs).

## Conventions

- New datasets go under `/srv/disk00/ctadler/uni2ts/datasets`. If a dataset is a
  HuggingFace `datasets` arrow folder with `item_id/start/freq/target`, just add
  a `groups:` entry; other formats need a loader branch in `data.py`.
- Generated `data/` and `results/` are gitignored — regenerate, don't commit.
- Reference implementations live in `uni2ts/experiments/mech_interp/.../models/`
  (adapters) and `gift-eval/moiraic_eval/` (visualisation, evaluation worker).
