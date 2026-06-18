"""Calibration and accuracy metrics for quantile forecasts.

All functions take aligned arrays

    quantiles : float [n, Q, H]   forecast at each level / lead time
    actuals   : float [n, H]      ground truth (may contain NaN; masked out)
    levels    : float [Q]         quantile levels, ascending (median at Q//2)

and return tidy ``pandas`` frames so the notebook can plot reliability diagrams,
coverage-vs-lead-time curves, pinball loss, etc.

Key ideas
---------
* **Coverage** at level q = fraction of actuals that fall at/below the predicted
  q-quantile. A well-calibrated model has coverage ~= q (reliability diagram).
* **Pinball / quantile loss** is the proper scoring rule for a single quantile.
* **Mean weighted quantile loss (wQL)** averages pinball loss over all levels --
  a CRPS-like summary of overall probabilistic accuracy.
* **Central interval coverage**: for a target level like 0.8, the fraction of
  actuals inside [q_{0.1}, q_{0.9}] should be ~0.8.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _pinball(y: np.ndarray, pred: np.ndarray, q: float) -> np.ndarray:
    """Element-wise pinball loss for quantile level q."""
    diff = y - pred
    return np.maximum(q * diff, (q - 1.0) * diff)


def coverage_by_level(quantiles, actuals, levels) -> pd.DataFrame:
    """Empirical coverage per level, aggregated over all series and lead times."""
    actuals = np.asarray(actuals, dtype=np.float64)
    mask = ~np.isnan(actuals)
    rows = []
    for qi, q in enumerate(levels):
        pred = np.asarray(quantiles[:, qi, :], dtype=np.float64)
        below = (actuals <= pred) & mask
        cov = below.sum() / mask.sum()
        rows.append({"level": float(q), "coverage": float(cov), "gap": float(cov - q)})
    return pd.DataFrame(rows)


def coverage_by_lead(quantiles, actuals, levels, lead_time=None) -> pd.DataFrame:
    """Empirical coverage per (level, lead_time).

    ``lead_time`` labels the H columns; pass a group's stored ``lead_time`` so a
    sparse ``save_horizons`` grid is reported with the true lead values instead
    of positional 1..H. Defaults to 1..H."""
    actuals = np.asarray(actuals, dtype=np.float64)
    H = actuals.shape[1]
    leads = np.arange(1, H + 1) if lead_time is None else np.asarray(lead_time)
    mask = ~np.isnan(actuals)
    rows = []
    for qi, q in enumerate(levels):
        pred = np.asarray(quantiles[:, qi, :], dtype=np.float64)
        below = (actuals <= pred) & mask
        for h in range(H):
            denom = mask[:, h].sum()
            cov = below[:, h].sum() / denom if denom else np.nan
            rows.append({"level": float(q), "lead_time": int(leads[h]), "coverage": float(cov)})
    return pd.DataFrame(rows)


def pinball_by_level(quantiles, actuals, levels) -> pd.DataFrame:
    """Mean pinball loss per level (aggregated over series and lead times)."""
    actuals = np.asarray(actuals, dtype=np.float64)
    mask = ~np.isnan(actuals)
    rows = []
    for qi, q in enumerate(levels):
        pred = np.asarray(quantiles[:, qi, :], dtype=np.float64)
        loss = _pinball(actuals, pred, q)
        rows.append({"level": float(q), "pinball": float(loss[mask].mean())})
    return pd.DataFrame(rows)


def interval_coverage(quantiles, actuals, levels) -> pd.DataFrame:
    """Coverage of central prediction intervals built from symmetric level pairs
    (e.g. levels 0.1 and 0.9 -> nominal 0.8 interval)."""
    actuals = np.asarray(actuals, dtype=np.float64)
    mask = ~np.isnan(actuals)
    levels = list(map(float, levels))
    rows = []
    for qi, ql in enumerate(levels):
        qu = round(1.0 - ql, 6)
        if ql >= 0.5 or qu not in [round(x, 6) for x in levels]:
            continue
        ui = [round(x, 6) for x in levels].index(qu)
        lo = np.asarray(quantiles[:, qi, :], dtype=np.float64)
        hi = np.asarray(quantiles[:, ui, :], dtype=np.float64)
        inside = (actuals >= lo) & (actuals <= hi) & mask
        nominal = qu - ql
        cov = inside.sum() / mask.sum()
        rows.append({"nominal": float(nominal), "coverage": float(cov), "gap": float(cov - nominal)})
    return pd.DataFrame(rows)


def pce(quantiles, actuals, levels) -> float:
    """Probabilistic Calibration Error (PCE).

    PCE = (1/|Q|) * sum_{q in Q} |q - empirical_coverage(q)|

    Measures the mean absolute gap between nominal and empirical CDFs.
    Bounded in [0, 0.5]; lower is better-calibrated.
    """
    cov = coverage_by_level(quantiles, actuals, levels)
    return float(cov["gap"].abs().mean())


def cce(quantiles, actuals, levels) -> float:
    """Centered Calibration Error (CCE).

    CCE = (1/|S|) * sum_{s in S} (s - empirical_interval_coverage(s))

    Measures systematic directional miscalibration of central intervals.
    Positive -> overconfident (model intervals are too narrow; under-covers);
    negative -> underconfident (model intervals are too wide; over-covers).
    """
    ic = interval_coverage(quantiles, actuals, levels)
    if ic.empty:
        return float("nan")
    return float((ic["nominal"] - ic["coverage"]).mean())


def summary(quantiles, actuals, levels) -> dict:
    """Headline numbers: wQL, PCE, CCE, and median (point) MAE."""
    pin = pinball_by_level(quantiles, actuals, levels)
    actuals = np.asarray(actuals, dtype=np.float64)
    mask = ~np.isnan(actuals)
    median_idx = len(levels) // 2
    med = np.asarray(quantiles[:, median_idx, :], dtype=np.float64)
    mae = np.abs(actuals - med)[mask].mean()
    scale = np.abs(actuals[mask]).mean() + 1e-8
    return {
        "wql": float(2.0 * pin["pinball"].mean()),     # CRPS-like aggregate
        "wql_normalized": float(2.0 * pin["pinball"].mean() / scale),
        "pce": pce(quantiles, actuals, levels),
        "cce": cce(quantiles, actuals, levels),
        "median_mae": float(mae),
        "n_obs": int(mask.sum()),
    }


def evaluate_group(group: dict, levels) -> dict:
    """Convenience wrapper: run every metric for one loaded forecast group."""
    q, a = group["quantiles"], group["actuals"]
    lead = group.get("lead_time")
    return {
        "summary": summary(q, a, levels),
        "coverage_by_level": coverage_by_level(q, a, levels),
        "coverage_by_lead": coverage_by_lead(q, a, levels, lead),
        "pinball_by_level": pinball_by_level(q, a, levels),
        "interval_coverage": interval_coverage(q, a, levels),
        "pce": pce(q, a, levels),
        "cce": cce(q, a, levels),
    }
