"""Generate the example notebooks with nbformat (guarantees valid .ipynb).

Run once: ``python notebooks/_make_notebooks.py``. Re-run to regenerate after
editing the cell sources below. The notebooks are committed, so most users
never need to run this.
"""
import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
from pathlib import Path

HERE = Path(__file__).resolve().parent

SETUP = r'''import sys
from pathlib import Path

# Make the package importable and locate the repo root.
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from timesfm_forecasting.config import load_config

cfg = load_config(ROOT / "config" / "default.yaml")
print("raw file     :", cfg.raw_file)
print("forecast file:", cfg.forecast_file)'''

# --------------------------------------------------------------- explore data
explore = new_notebook()
explore.cells = [
    new_markdown_cell(
        "# 01 · Explore the dataset\n\n"
        "Loads the grouped time-series collection built by "
        "`scripts/01_build_dataset.py` and shows the groupings (domain → dataset "
        "→ frequency, plus the hierarchical group) and some example series.\n\n"
        "Run `python scripts/01_build_dataset.py` first if `data/raw/series.h5` "
        "does not exist yet."
    ),
    new_code_cell(SETUP),
    new_markdown_cell(
        "## Grouping structure\n\n"
        "`metadata.csv` is the index for slicing the data. Each series belongs to "
        "a domain (coarse), a dataset (mid), and a `group_id = dataset__freq` "
        "(fine)."
    ),
    new_code_cell(r'''meta = pd.read_csv(cfg.raw_file.with_name("metadata.csv"))
print("total series:", len(meta))
display(meta.groupby(["domain", "dataset", "freq"]).size().rename("n_series").reset_index())'''),
    new_code_cell(r'''# Series length distribution -- most series are long (>= 1000 obs).
fig, ax = plt.subplots(figsize=(7, 3))
meta["n_obs"].plot.hist(bins=40, ax=ax)
ax.axvline(1000, color="r", ls="--", label="1000 obs")
ax.set_xlabel("series length (observations)"); ax.legend(); plt.show()'''),
    new_markdown_cell(
        "## Example series, one per group\n\n"
        "The raw HDF5 stores each group as a `[n, L]` matrix (NaN-padded) plus a "
        "`length` vector."
    ),
    new_code_cell(r'''from timesfm_forecasting.storage import load_raw
raw = load_raw(cfg.raw_file)

gids = list(raw.keys())
fig, axes = plt.subplots(len(gids), 1, figsize=(11, 2.0 * len(gids)), squeeze=False)
for ax, gid in zip(axes[:, 0], gids):
    g = raw[gid]
    series = g["target"][0, : int(g["length"][0])]
    ax.plot(series, lw=0.7)
    ax.set_title(f"{gid}  ({g['attrs']['domain']})", fontsize=9, loc="left")
fig.tight_layout(); plt.show()'''),
    new_markdown_cell(
        "## Hierarchical group\n\n"
        "`hierarchical_sales` encodes a nested hierarchy in its `item_id`; the "
        "metadata exposes parsed levels so the data can be grouped hierarchically."
    ),
    new_code_cell(r'''h = meta[meta["hierarchical"]].copy()
if len(h):
    display(h[["item_id", "hierarchy", "hierarchy_depth", "n_obs"]].head(10))
else:
    print("No hierarchical group selected in this build.")'''),
]

# ---------------------------------------------------------- visualize forecasts
viz = new_notebook()
viz.cells = [
    new_markdown_cell(
        "# 02 · Visualize forecasts & calibration\n\n"
        "Loads the TimesFM 2.5 quantile forecasts from "
        "`scripts/02_run_forecasts.py` and shows forecast fans against the "
        "held-out actuals, plus calibration diagnostics (reliability diagram, "
        "coverage vs lead time, pinball loss).\n\n"
        "Run `scripts/01_build_dataset.py` and `scripts/02_run_forecasts.py` "
        "first."
    ),
    new_code_cell(SETUP),
    new_code_cell(r'''from timesfm_forecasting.storage import load_forecasts
from timesfm_forecasting import metrics

data = load_forecasts(cfg.forecast_file)
levels = data["quantile_levels"]
groups = data["groups"]
print("quantile levels:", levels)
print("groups:", list(groups.keys()))'''),
    new_markdown_cell(
        "## Forecast fan for a single series\n\n"
        "Shows the tail of the context, the median forecast, and the "
        "10–90 / 20–80 / 30–70% quantile bands against the true future."
    ),
    new_code_cell(r'''def plot_forecast(gid, row=0, ctx_tail=200):
    g = groups[gid]
    ctx = g["context"][row]
    ctx = ctx[~np.isnan(ctx)][-ctx_tail:]
    actual = g["actuals"][row]
    q = g["quantiles"][row]          # [Q, H]
    H = actual.shape[0]
    t_ctx = np.arange(-len(ctx), 0)
    t_fut = np.arange(1, H + 1)

    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.plot(t_ctx, ctx, color="0.3", lw=0.8, label="context")
    ax.plot(t_fut, actual, color="k", lw=1.2, label="actual")
    med = len(levels) // 2
    ax.plot(t_fut, q[med], color="C0", lw=1.2, label="median forecast")
    for lo in range(med):
        ax.fill_between(t_fut, q[lo], q[-(lo + 1)], color="C0", alpha=0.12, lw=0)
    ax.axvline(0, color="r", ls=":", lw=0.8)
    sid = int(g["series_id"][row])
    ax.set_title(f"{gid}  series_id={sid}", loc="left")
    ax.legend(loc="upper left", fontsize=8); plt.show()

plot_forecast(list(groups)[0], row=0)'''),
    new_code_cell(r'''# One example from each group.
for gid in groups:
    plot_forecast(gid, row=0)'''),
    new_markdown_cell(
        "## Reliability diagram (calibration)\n\n"
        "Empirical coverage of each predicted quantile vs its nominal level. "
        "Points on the diagonal = perfectly calibrated."
    ),
    new_code_cell(r'''fig, ax = plt.subplots(figsize=(5, 5))
ax.plot([0, 1], [0, 1], "k--", lw=1)
for gid, g in groups.items():
    cov = metrics.coverage_by_level(g["quantiles"], g["actuals"], levels)
    ax.plot(cov["level"], cov["coverage"], marker="o", ms=4, label=gid)
ax.set_xlabel("nominal quantile"); ax.set_ylabel("empirical coverage")
ax.set_title("Reliability diagram"); ax.legend(fontsize=7); plt.show()'''),
    new_markdown_cell(
        "## Coverage vs lead time\n\n"
        "Coverage of the central 80% interval (levels 0.1–0.9) as the forecast "
        "reaches further into the future."
    ),
    new_code_cell(r'''fig, ax = plt.subplots(figsize=(9, 4))
for gid, g in groups.items():
    cl = metrics.coverage_by_lead(g["quantiles"], g["actuals"], levels)
    lo = cl[np.isclose(cl["level"], 0.1)].set_index("lead_time")["coverage"]
    hi = cl[np.isclose(cl["level"], 0.9)].set_index("lead_time")["coverage"]
    ax.plot(hi.index, (hi - lo).values, label=gid)
ax.axhline(0.8, color="k", ls="--", lw=1, label="nominal 0.8")
ax.set_xlabel("lead time"); ax.set_ylabel("central 80% interval coverage")
ax.legend(fontsize=7); plt.show()'''),
    new_markdown_cell("## Per-group summary metrics"),
    new_code_cell(r'''rows = []
for gid, g in groups.items():
    s = metrics.summary(g["quantiles"], g["actuals"], levels)
    rows.append({"group_id": gid, **g["attrs"], **s})
summary_df = pd.DataFrame(rows)
display(summary_df)'''),
]

# ------------------------------------------------- stride / rolling forecasts
stride = new_notebook()
stride.cells = [
    new_markdown_cell(
        "# 03 · Strided (rolling-origin) forecasts\n\n"
        "`scripts/02_run_forecasts.py` can forecast at a fixed **stride** instead "
        "of one random window per series. With `forecast.stride = s` it makes a "
        "forecast every `s` steps along each series (a *rolling origin*): a series "
        "of length `context + horizon + K` yields about `K/s` windows. Denser "
        "strides balloon the row count, so `forecast.max_forecasts_per_group` "
        "caps the total per group and `forecast.save_horizons` keeps only a chosen "
        "subset of lead times.\n\n"
        "This notebook visualises those rolling windows and the sparse lead-time "
        "grid. Point it at a strided run via the `TFF_FORECAST_FILE` env var, or "
        "set `forecast.stride > 0` in the config and rerun stage 2.\n\n"
        "    TFF_FORECAST_FILE=data/forecasts/forecasts.h5 jupyter lab"
    ),
    new_code_cell(SETUP),
    new_code_cell(r'''import os
from timesfm_forecasting.storage import load_forecasts

# Honour TFF_FORECAST_FILE so this notebook can target a strided run without
# editing the config; otherwise use the configured forecast file. Relative paths
# are resolved against the repo root (the notebook may run from notebooks/).
forecast_file = os.environ.get("TFF_FORECAST_FILE")
forecast_file = (ROOT / forecast_file) if forecast_file else cfg.forecast_file
print("forecast file:", forecast_file)

data = load_forecasts(forecast_file)
levels = data["quantile_levels"]
groups = data["groups"]
print("config stride:", cfg.stride, " cap/group:", cfg.max_forecasts_per_group)
print("groups:", list(groups.keys()))'''),
    new_markdown_cell(
        "## How many windows did each group get?\n\n"
        "With `stride > 0` a single series contributes several rows, one per "
        "rolling cutoff (`cutoff_offset` = steps before the natural series end). "
        "The `stride` attribute and the stored `lead_time` grid are read back "
        "from the file."
    ),
    new_code_cell(r'''rows = []
for gid, g in groups.items():
    sid = g["series_id"]
    _, counts = np.unique(sid, return_counts=True)
    rows.append({
        "group_id": gid,
        "stride_attr": int(g["attrs"].get("stride", 0)),
        "n_rows": len(sid),
        "n_series": len(counts),
        "max_windows_per_series": int(counts.max()),
        "horizon": int(g["attrs"].get("horizon", g["lead_time"][-1])),
        "n_lead_saved": len(g["lead_time"]),
        "lead_time": list(map(int, g["lead_time"])),
    })
display(pd.DataFrame(rows))'''),
    new_markdown_cell(
        "## Rolling-origin forecasts for one series\n\n"
        "Each forecast is placed on a shared timeline (`t = 0` is the natural "
        "series end). A window made at `cutoff_offset = o` forecasts the lead "
        "times stored in `lead_time`, landing at `t = -o + lead`. Overlapping "
        "fans show the model re-forecasting the same region from successively "
        "later origins."
    ),
    new_code_cell(r'''def pick_busiest(groups):
    """Group id + series id with the most rolling windows (best for plotting)."""
    best = (None, None, 0)
    for gid, g in groups.items():
        sids, counts = np.unique(g["series_id"], return_counts=True)
        j = int(counts.argmax())
        if counts[j] > best[2]:
            best = (gid, int(sids[j]), int(counts[j]))
    return best

def plot_rolling(gid, sid=None, max_windows=12):
    g = groups[gid]
    if sid is None:
        sids, counts = np.unique(g["series_id"], return_counts=True)
        sid = int(sids[counts.argmax()])
    rows = np.where(g["series_id"] == sid)[0]
    # earliest cutoff (largest offset) first -> left-to-right in time
    rows = rows[np.argsort(-g["cutoff_offset"][rows])]
    if len(rows) > max_windows:
        rows = rows[np.linspace(0, len(rows) - 1, max_windows).astype(int)]
    lead = g["lead_time"]
    med = len(levels) // 2

    fig, ax = plt.subplots(figsize=(12, 4))
    # historical context of the earliest window as a faint reference line
    r0 = rows[0]
    ctx = g["context"][r0]
    ctx = ctx[~np.isnan(ctx)]
    off0 = int(g["cutoff_offset"][r0])
    ax.plot(np.arange(-off0 - len(ctx), -off0), ctx, color="0.6", lw=0.6, zorder=1)

    colors = plt.cm.viridis(np.linspace(0, 0.9, len(rows)))
    for c, r in zip(colors, rows):
        off = int(g["cutoff_offset"][r])
        x = -off + lead
        q = g["quantiles"][r]
        ax.fill_between(x, q[0], q[-1], color=c, alpha=0.15, lw=0)
        ax.plot(x, q[med], color=c, lw=1.2, marker="o", ms=2.5)
        ax.plot(x, g["actuals"][r], color="k", lw=0.8, marker=".", ms=3, zorder=3)
        ax.axvline(-off, color=c, ls=":", lw=0.6, alpha=0.6)
    ax.set_xlabel("time relative to natural series end (t=0)")
    ax.set_ylabel("value")
    ax.set_title(f"{gid}  series_id={sid}  ({len(rows)} rolling windows shown)  "
                 f"black = actuals", loc="left", fontsize=10)
    plt.show()

bg, bs, bn = pick_busiest(groups)
print(f"busiest: {bg} series_id={bs} with {bn} windows")
if bn > 1:
    plot_rolling(bg, bs)
else:
    print("Only one window per series in this file -- rerun stage 2 with "
          "forecast.stride > 0 to see rolling forecasts.")'''),
    new_markdown_cell(
        "## Stride spacing & sparse lead times\n\n"
        "The cutoff offsets of a single (uncapped) series step by exactly "
        "`stride`; the stored lead times are the (possibly sparse) "
        "`save_horizons` grid."
    ),
    new_code_cell(r'''g = groups[bg]
offs = np.sort(np.unique(g["cutoff_offset"][g["series_id"] == bs]))
spacing = np.diff(offs)
print(f"{bg} series {bs}: {len(offs)} cutoffs, offset spacing (first 10):",
      list(map(int, spacing[:10])))

fig, ax = plt.subplots(1, 2, figsize=(11, 3))
ax[0].plot(offs, "o-", ms=3); ax[0].set_title("cutoff_offset per window")
ax[0].set_xlabel("window #"); ax[0].set_ylabel("cutoff_offset (steps back)")
lt = g["lead_time"]
ax[1].stem(lt, np.ones_like(lt))
ax[1].set_title(f"stored lead times (n={len(lt)})")
ax[1].set_xlabel("lead time (T+h)"); ax[1].set_yticks([])
fig.tight_layout(); plt.show()'''),
    new_markdown_cell(
        "## Forecast skill vs lead time\n\n"
        "Pooling the many rolling windows gives a stable estimate of how pinball "
        "loss grows with the lead time (only the saved lead times appear)."
    ),
    new_code_cell(r'''from timesfm_forecasting import metrics

fig, ax = plt.subplots(figsize=(9, 4))
for gid, g in groups.items():
    lead = g["lead_time"]
    # mean pinball loss across levels, per stored lead time
    cl = metrics.coverage_by_lead(g["quantiles"], g["actuals"], levels)
    lo = cl[np.isclose(cl["level"], 0.1)].set_index("lead_time")["coverage"]
    hi = cl[np.isclose(cl["level"], 0.9)].set_index("lead_time")["coverage"]
    width = (hi - lo)
    ax.plot(lead, width.values, marker="o", ms=3, label=gid)
ax.axhline(0.8, color="k", ls="--", lw=1, label="nominal 0.8")
ax.set_xlabel("lead time (T+h)"); ax.set_ylabel("central 80% interval coverage")
ax.set_title("Coverage vs (sparse) lead time, pooled over rolling windows")
ax.legend(fontsize=7); plt.show()'''),
]

for name, nb in [
    ("01_explore_data.ipynb", explore),
    ("02_visualize_forecasts.ipynb", viz),
    ("03_stride_forecasts.ipynb", stride),
]:
    nbf.write(nb, HERE / name)
    print("wrote", HERE / name)
