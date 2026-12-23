"""Lag-correlation functions (pure, unit tested).

Lags are always built by calendar-date arithmetic, never by row shifting, so a missing
day never silently turns "lag 1" into "lag 2".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def add_date_lags(df: pd.DataFrame, series: pd.Series, lags: range, prefix: str) -> pd.DataFrame:
    """Join series (indexed by date) onto df['date'] at each lag: prefix{k} = series[date - k days].

    Dates not present in `series` give NaN (not zero).
    """
    out = df.copy()
    idx = pd.to_datetime(series.index)
    s = pd.Series(series.values, index=idx)
    d = pd.to_datetime(out["date"])
    for k in lags:
        out[f"{prefix}{k}"] = (d - pd.Timedelta(days=k)).map(s).values
    return out


def add_differences(df: pd.DataFrame, y: str, x_prefix: str, lags: range,
                    y_prev: str) -> pd.DataFrame:
    """Day-to-day changes: d_{y} = y_t - y_{t-1}; d{x_prefix}k = x_{t-k} - x_{t-k-1}.

    Differencing removes the slow seasonal rise shared by fires and PM2.5, so what is left
    is whether a jump in fires is followed by a jump in PM2.5 k days later. `y_prev` must
    hold y on the previous calendar day (NaN if that day is missing), and x_prefix{k+1}
    must exist for every k in lags.
    """
    out = df.copy()
    out[f"d_{y}"] = out[y] - out[y_prev]
    for k in lags:
        out[f"d{x_prefix}{k}"] = out[f"{x_prefix}{k}"] - out[f"{x_prefix}{k + 1}"]
    return out


def lag_correlations(df: pd.DataFrame, x_prefix: str, y: str, lags: range,
                     method: str = "spearman") -> pd.DataFrame:
    """Correlation of y with x_prefix{k} for each lag k, using pairwise-complete rows."""
    rows = []
    for k in lags:
        sub = df[[f"{x_prefix}{k}", y]].dropna()
        n = len(sub)
        if n < 10 or sub.iloc[:, 0].nunique() < 2 or sub.iloc[:, 1].nunique() < 2:
            rows.append({"lag": k, "r": np.nan, "p": np.nan, "n": n})
            continue
        if method == "spearman":
            r, p = stats.spearmanr(sub.iloc[:, 0], sub.iloc[:, 1])
        else:
            r, p = stats.pearsonr(sub.iloc[:, 0], sub.iloc[:, 1])
        rows.append({"lag": k, "r": float(r), "p": float(p), "n": n})
    return pd.DataFrame(rows)


def block_bootstrap_ci(df: pd.DataFrame, x: str, y: str, block: int, reps: int, seed: int,
                       group: str = "year", method: str = "spearman",
                       alpha: float = 0.05) -> tuple[float, float]:
    """Moving-block bootstrap CI for a correlation, resampling blocks within each group.

    Blocks of consecutive rows keep the short-range autocorrelation that a plain bootstrap
    would destroy (which would make the CI too narrow).
    """
    rng = np.random.default_rng(seed)
    d = df[[group, x, y]].dropna()
    groups = [g[[x, y]].to_numpy() for _, g in d.groupby(group) if len(g) >= block]
    if not groups:
        return (np.nan, np.nan)
    est = []
    for _ in range(reps):
        parts = []
        for g in groups:
            n = len(g)
            n_blocks = int(np.ceil(n / block))
            starts = rng.integers(0, n - block + 1, size=n_blocks)
            parts.append(np.concatenate([g[s:s + block] for s in starts])[:n])
        sample = np.concatenate(parts)
        if method == "spearman":
            r = stats.spearmanr(sample[:, 0], sample[:, 1])[0]
        else:
            r = np.corrcoef(sample[:, 0], sample[:, 1])[0, 1]
        est.append(r)
    lo, hi = np.nanpercentile(est, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def peak_lag(corr: pd.DataFrame) -> int:
    """Lag with the largest correlation (ties -> smallest lag)."""
    c = corr.dropna(subset=["r"])
    if c.empty:
        raise ValueError("no valid correlations")
    return int(c.sort_values(["r", "lag"], ascending=[False, True]).iloc[0]["lag"])
