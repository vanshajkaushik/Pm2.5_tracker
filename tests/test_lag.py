import numpy as np
import pandas as pd
import pytest

from src.pm25.lag import add_date_lags, block_bootstrap_ci, lag_correlations, peak_lag


def test_add_date_lags_uses_calendar_not_rows():
    fires = pd.Series([10, 20, 30, 40], index=pd.to_datetime(["2020-10-01", "2020-10-02", "2020-10-03", "2020-10-04"]))
    # PM has a missing day (Oct 3): lag 1 for Oct 4 must still be Oct 3's fires
    pm = pd.DataFrame({"date": pd.to_datetime(["2020-10-01", "2020-10-02", "2020-10-04"]), "pm": [1, 2, 3]})
    out = add_date_lags(pm, fires, range(0, 3), "f")
    assert out.loc[2, "f0"] == 40
    assert out.loc[2, "f1"] == 30
    assert out.loc[2, "f2"] == 20
    assert np.isnan(out.loc[0, "f1"])          # before data start -> NaN, not 0


def test_lag_correlation_recovers_known_lag():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2020-09-01", periods=200)
    fires = pd.Series(rng.poisson(50, 200).astype(float), index=dates)
    pm = 2 * fires.shift(3) + rng.normal(0, 5, 200)          # true lag = 3
    df = pd.DataFrame({"date": dates, "pm": pm.values})
    df = add_date_lags(df, fires, range(0, 8), "f")
    corr = lag_correlations(df, "f", "pm", range(0, 8))
    assert peak_lag(corr) == 3
    assert corr.set_index("lag").loc[3, "r"] > 0.8
    assert corr.set_index("lag").loc[0, "r"] < 0.3


def test_lag_correlation_handles_too_few_rows():
    df = pd.DataFrame({"f0": [1, 2, 3], "pm": [3, 2, 1]})
    out = lag_correlations(df, "f", "pm", range(0, 1))
    assert np.isnan(out["r"].iloc[0]) and out["n"].iloc[0] == 3


def test_peak_lag_ties_choose_smallest():
    assert peak_lag(pd.DataFrame({"lag": [0, 1, 2], "r": [0.5, 0.7, 0.7]})) == 1


def test_block_bootstrap_is_reproducible_and_covers_estimate():
    rng = np.random.default_rng(1)
    n = 150
    x = rng.normal(size=n)
    df = pd.DataFrame({"year": np.repeat([2019, 2020], n // 2), "x": x, "y": x + rng.normal(size=n)})
    a = block_bootstrap_ci(df, "x", "y", block=7, reps=200, seed=42)
    b = block_bootstrap_ci(df, "x", "y", block=7, reps=200, seed=42)
    assert a == b
    from scipy.stats import spearmanr
    r = spearmanr(df["x"], df["y"])[0]
    assert a[0] < r < a[1]


def test_add_differences():
    from src.pm25.lag import add_differences
    df = pd.DataFrame({"pm25": [10.0, 30.0], "pm25_prev": [np.nan, 10.0],
                       "f0": [5.0, 8.0], "f1": [2.0, 5.0], "f2": [1.0, 2.0]})
    out = add_differences(df, "pm25", "f", range(0, 2), "pm25_prev")
    assert np.isnan(out.loc[0, "d_pm25"]) and out.loc[1, "d_pm25"] == 20
    assert out["df0"].tolist() == [3.0, 3.0]
    assert out["df1"].tolist() == [1.0, 3.0]


def test_differencing_removes_shared_trend():
    # Two series that share only a trend correlate strongly in levels but not in changes.
    rng = np.random.default_rng(3)
    dates = pd.date_range("2020-09-01", periods=120)
    trend = np.linspace(0, 100, 120)
    fires = pd.Series(trend + rng.normal(0, 5, 120), index=dates)
    pm = trend + rng.normal(0, 5, 120)
    df = pd.DataFrame({"date": dates, "pm25": pm})
    df = add_date_lags(df, fires, range(0, 2), "f")
    df = add_date_lags(df, df.set_index("date")["pm25"], range(1, 2), "pm25_l")
    from src.pm25.lag import add_differences
    df = add_differences(df, "pm25", "f", range(0, 1), "pm25_l1")
    lvl = lag_correlations(df, "f", "pm25", range(0, 1))["r"].iloc[0]
    chg = lag_correlations(df, "df", "d_pm25", range(0, 1))["r"].iloc[0]
    assert lvl > 0.9 and abs(chg) < 0.25
