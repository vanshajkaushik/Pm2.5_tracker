"""Lag analysis, distributed-lag regression with HAC errors, and robustness checks.

Writes:
  reports/results.json          every number quoted in README.md / REPORT.md
  reports/tables/*.csv          lag correlations, model coefficients, robustness grid
"""
from __future__ import annotations

import json
import warnings
from datetime import date

import duckdb
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from .config import DB_PATH, ROOT, SQL_DIR, TABLE_DIR, load_config
from .lag import add_date_lags, add_differences, block_bootstrap_ci, lag_correlations, peak_lag

warnings.filterwarnings("ignore", category=FutureWarning)

VARIANT_UNITS = {  # how one model "unit" of the fire variable is defined
    "n_fires": (100, "100 detections (nominal+high conf.)"),
    "n_fires_high": (100, "100 detections (high conf. only)"),
    "n_fires_all": (100, "100 detections (all conf.)"),
    "n_fires_core": (100, "100 detections (Punjab sub-box)"),
    "frp_sum": (1000, "1,000 MW summed FRP"),
}


# --------------------------------------------------------------------------- data access
def query(con, name: str, **params) -> pd.DataFrame:
    sql = (SQL_DIR / "queries" / name).read_text().format(**params)
    return con.execute(sql).df()


def load_panel(con, cfg: dict, series: str, variant: str = "n_fires") -> pd.DataFrame:
    df = query(con, "panel.sql", series=series, variant=variant)
    df["date"] = pd.to_datetime(df["date"])
    diw = pd.to_datetime(cfg["analysis"]["diwali_dates"])
    lo, hi = cfg["analysis"]["diwali_window_days"]
    delta = df["date"].values[:, None] - diw.values[None, :]
    days = delta.astype("timedelta64[D]").astype(int)
    df["diwali"] = ((days >= lo) & (days <= hi)).any(axis=1).astype(int)
    df["diwali_pm3"] = ((days >= -3) & (days <= 3)).any(axis=1)
    season_start = pd.to_datetime(df["year"].astype(str) + "-" + cfg["period"]["start_mmdd"])
    df["day_of_season"] = (df["date"] - season_start).dt.days
    df["mmdd"] = df["date"].dt.strftime("%m-%d")
    prev = add_date_lags(df[["date"]], df.set_index("date")["pm25"], range(1, 2), "pm25_l")
    df["pm25_prev"] = prev["pm25_l1"].values
    df = add_differences(df, "pm25", "f", range(0, cfg["analysis"]["max_lag"] + 1), "pm25_prev")
    return df


def in_window(df: pd.DataFrame, window: list[str]) -> pd.Series:
    return (df["mmdd"] >= window[0]) & (df["mmdd"] <= window[1])


# --------------------------------------------------------------------------- lag analysis
def lag_by_wind(df: pd.DataFrame, cfg: dict, wind_col: str = "wind_nw", kind: str = "level") -> pd.DataFrame:
    """kind='level': corr(PM_t, F_{t-k}); kind='change': corr(dPM_t, dF_{t-k})."""
    a = cfg["analysis"]
    lags = range(0, a["max_lag"] + 1)
    xp, yv = ("f", "pm25") if kind == "level" else ("df", "d_pm25")
    out = []
    for label, mask in (("All days", pd.Series(True, index=df.index)),
                        ("Wind from NW/N", df[wind_col] == True),  # noqa: E712
                        ("Other wind", df[wind_col] == False)):  # noqa: E712
        sub = df[mask]
        c = lag_correlations(sub, xp, yv, lags, method="spearman")
        cis = [block_bootstrap_ci(sub, f"{xp}{k}", yv, a["bootstrap_block"], a["bootstrap_reps"],
                                  a["seed"] + k) for k in lags]
        c["ci_lo"] = [x[0] for x in cis]
        c["ci_hi"] = [x[1] for x in cis]
        c["condition"] = label
        c["kind"] = kind
        out.append(c)
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------- model
def fit_dl_model(df: pd.DataFrame, cfg: dict, variant: str = "n_fires", wind_col: str = "wind_nw",
                 trend: bool = False) -> dict:
    """Distributed-lag OLS: PM2.5 on fire lags 0..K, each interacted with the NW-wind flag.

    Controls: wind speed, temperature, humidity, boundary-layer height, day-of-week,
    Diwali flag, year fixed effects (+ optional quadratic seasonal trend).
    Standard errors: Newey-West HAC computed within each season (hac-panel, groups=year).
    """
    a = cfg["analysis"]
    K = a["dl_max_lag"]
    unit, unit_label = VARIANT_UNITS[variant]
    d = df.copy()
    for k in range(K + 1):
        d[f"F{k}"] = d[f"f{k}"] / unit
    d["nw"] = d[wind_col].astype(float)
    d["blh_100m"] = d["blh_m"] / 100
    cols = [f"F{k}" for k in range(K + 1)] + ["nw", "ws10_ms", "temp_c", "rh_pct", "blh_100m", "pm25"]
    d = d.dropna(subset=cols).sort_values(["year", "date"]).reset_index(drop=True)
    if d["year"].nunique() < 2 or len(d) < 60:
        return {"ok": False, "n": len(d)}
    fl = [f"F{k}" for k in range(K + 1)]
    formula = ("pm25 ~ " + " + ".join(fl) + " + nw + " + " + ".join(f"{f}:nw" for f in fl)
               + " + ws10_ms + temp_c + rh_pct + blh_100m + C(dow) + diwali + C(year)")
    if trend:
        d["t1"] = d["day_of_season"] / 100
        d["t2"] = d["t1"] ** 2
        formula += " + t1 + t2"
    res = smf.ols(formula, data=d).fit(cov_type="hac-panel",
                                       cov_kwds={"groups": d["year"].astype(int).values,
                                                 "maxlags": a["hac_maxlags"]})

    def lincomb(weights: dict) -> dict:
        names = res.params.index
        L = np.array([[weights.get(n, 0.0) for n in names]])
        t = res.t_test(L)
        ci = np.asarray(t.conf_int()).ravel()
        return {"est": float(np.asarray(t.effect).ravel()[0]), "lo": float(ci[0]), "hi": float(ci[1]),
                "p": float(np.asarray(t.pvalue).ravel()[0])}

    cum_other = lincomb({f: 1.0 for f in fl})
    cum_nw = lincomb({**{f: 1.0 for f in fl}, **{f"{f}:nw": 1.0 for f in fl}})
    diff = lincomb({f"{f}:nw": 1.0 for f in fl})

    # Fire-associated PM2.5 in the core window: mean over core days of sum_k (b_k + c_k*NW) F_k.
    core = in_window(d, cfg["period"]["core_window"])
    base = in_window(d, cfg["period"]["baseline_window"])
    w = {f: float(d.loc[core, f].mean()) for f in fl}
    w.update({f"{f}:nw": float((d.loc[core, f] * d.loc[core, "nw"]).mean()) for f in fl})
    contrib = lincomb(w)
    pm_core = float(d.loc[core, "pm25"].mean())
    pm_base = float(d.loc[base, "pm25"].mean()) if base.any() else np.nan
    spike = pm_core - pm_base
    return {
        "ok": True, "res": res, "data": d, "n": int(res.nobs), "years": sorted(d["year"].unique().tolist()),
        "unit_label": unit_label, "r2": float(res.rsquared), "cum_other": cum_other, "cum_nw": cum_nw,
        "nw_minus_other": diff, "contrib_core": contrib, "pm_core": pm_core, "pm_base": pm_base,
        "spike": spike,
        "share_of_level": {k: contrib[k] / pm_core for k in ("est", "lo", "hi")},
        "share_of_spike": ({k: contrib[k] / spike for k in ("est", "lo", "hi")} if spike and spike > 0 else None),
        "nw_share_core_days": float(d.loc[core, "nw"].mean()),
    }


def coef_table(m: dict) -> pd.DataFrame:
    res = m["res"]
    ci = res.conf_int()
    t = pd.DataFrame({"term": res.params.index, "coef": res.params.values, "ci_lo": ci[0].values,
                      "ci_hi": ci[1].values, "p_value": res.pvalues.values})
    return t[~t["term"].str.startswith(("C(year)", "Intercept"))].reset_index(drop=True)


# --------------------------------------------------------------------------- robustness
def robustness(con, cfg: dict) -> pd.DataFrame:
    main = cfg["main_city"]
    specs = [("Baseline", "Fire filter", main, "n_fires", {}),
             ("High-confidence fires only", "Fire filter", main, "n_fires_high", {}),
             ("All fires incl. low confidence", "Fire filter", main, "n_fires_all", {}),
             ("Punjab sub-box only", "Fire filter", main, "n_fires_core", {}),
             ("FRP-weighted (sum of FRP)", "Fire filter", main, "frp_sum", {}),
             ("Oct 1 - Nov 30 only", "Date window", main, "n_fires", {"window": ["10-01", "11-30"]}),
             ("Oct 15 - Nov 30 only", "Date window", main, "n_fires", {"window": ["10-15", "11-30"]}),
             ("Drop Diwali +/- 3 days", "Date window", main, "n_fires", {"drop_diwali": True}),
             ("Add seasonal trend", "Specification", main, "n_fires", {"trend": True}),
             ("Wind sector at 100 m", "Specification", main, "n_fires", {"wind_col": "wind_nw_100m"}),
             ("Wider sector (WSW-N)", "Specification", main, "n_fires", {"wind_col": "wind_nw_wide"})]
    for city in cfg["cities"]:
        if city != main:
            specs.append((city, "City set", city, "n_fires", {}))
    specs += [("NCR mean (>= 3 cities)", "City set", "NCR mean", "n_fires", {}),
              ("Delhi US Embassy station, 2018-2024", "City set", "Delhi (US Embassy)", "n_fires", {})]
    rows = []
    for label, group, series, variant, opt in specs:
        df = load_panel(con, cfg, series, variant)
        if "window" in opt:
            df = df[in_window(df, opt["window"])]
        if opt.get("drop_diwali"):
            df = df[~df["diwali_pm3"]]
        m = fit_dl_model(df, cfg, variant, wind_col=opt.get("wind_col", "wind_nw"), trend=opt.get("trend", False))
        if not m["ok"]:
            rows.append({"spec": label, "group": group, "n": m["n"], "ok": False})
            continue
        s = m["share_of_level"]
        rows.append({
            "spec": label, "group": group, "series": series, "fire_unit": m["unit_label"], "n": m["n"],
            "years": f"{min(m['years'])}-{max(m['years'])} ({len(m['years'])})", "ok": True,
            "cum_nw": m["cum_nw"]["est"], "cum_nw_lo": m["cum_nw"]["lo"], "cum_nw_hi": m["cum_nw"]["hi"],
            "cum_nw_p": m["cum_nw"]["p"],
            "cum_other": m["cum_other"]["est"], "cum_other_lo": m["cum_other"]["lo"],
            "cum_other_hi": m["cum_other"]["hi"], "cum_other_p": m["cum_other"]["p"],
            "share_level": s["est"], "share_level_lo": s["lo"], "share_level_hi": s["hi"],
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- main
def sig(p: float, n: int = 4) -> float:
    """p-values rounded to n significant figures (tiny float noise from parallel reads drops out)."""
    return float(f"{p:.{n}g}")


def r(x, nd=1):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def main() -> None:
    cfg = load_config()
    a = cfg["analysis"]
    main_city = cfg["main_city"]
    con = duckdb.connect(str(DB_PATH), read_only=True)
    out: dict = {"generated": date.today().isoformat(), "config": {
        "years_configured": cfg["period"]["years"], "core_window": cfg["period"]["core_window"],
        "nw_sector_deg": a["nw_sector_deg"], "dl_max_lag": a["dl_max_lag"], "max_lag": a["max_lag"],
        "hac_maxlags": a["hac_maxlags"], "min_stations": cfg["cleaning"]["min_stations_per_city_day"],
        "min_hours": cfg["cleaning"]["min_hours_per_station_day"]}}

    # ---------------- coverage and season summary
    cov = con.execute("""SELECT series, year(date) AS year, COUNT(*) AS days FROM pm_series
                         GROUP BY 1, 2 ORDER BY 1, 2""").df()
    out["pm_years_main"] = sorted(cov.loc[cov["series"] == main_city, "year"].astype(int).tolist())
    out["pm_years_missing"] = [y for y in cfg["period"]["years"] if y not in out["pm_years_main"]]
    p = cfg["period"]
    summ = query(con, "season_summary.sql", core_lo=p["core_window"][0], core_hi=p["core_window"][1],
                 base_lo=p["baseline_window"][0], base_hi=p["baseline_window"][1])
    summ.to_csv(TABLE_DIR / "season_summary.csv", index=False)
    dm = summ[summ["series"] == main_city].set_index("year")
    out["season_main"] = {int(y): {"baseline": r(v.pm25_baseline), "core": r(v.pm25_core),
                                   "peak7": r(v.peak_7d_mean), "peak7_date": str(v.peak_7d_center)[:10],
                                   "fires_core": int(v.fires_core), "days_core": int(v.days_core),
                                   "peak_fire_day": str(v.peak_fire_day)[:10],
                                   "adequate": bool(v.days_core >= a["min_core_days_for_yoy"])}
                          for y, v in dm.iterrows()}
    fires_all = con.execute("""SELECT year(date) AS year, SUM(n_fires) AS n FROM daily_fires
                               WHERE strftime(date, '%m-%d') BETWEEN ? AND ? GROUP BY 1 ORDER BY 1""",
                            p["core_window"]).df()
    out["fires_core_by_year"] = {int(y): int(n) for y, n in fires_all.values}
    yrs = [y for y in out["pm_years_main"] if out["season_main"][y]["adequate"]]
    out["yoy_years"] = yrs
    out["yoy_years_excluded"] = [y for y in out["pm_years_main"] if y not in yrs]
    out["pm_core_mean_main"] = r(np.mean([out["season_main"][y]["core"] for y in yrs]))
    out["pm_base_mean_main"] = r(np.mean([out["season_main"][y]["baseline"] for y in yrs]))
    out["pm_core_change_pct"] = r(100 * (out["season_main"][yrs[-1]]["core"] / out["season_main"][yrs[0]]["core"] - 1), 0)
    out["fires_change_pm_years_pct"] = r(100 * (out["fires_core_by_year"][yrs[-1]] / out["fires_core_by_year"][yrs[0]] - 1), 0)
    # Long-run check with the only series covering every configured year (US Embassy, single station)
    ue = summ[summ["series"] == "Delhi (US Embassy)"].set_index("year")
    ue = ue[ue["days_core"] >= a["min_core_days_for_yoy"]]
    if len(ue) >= 2:
        y0, y1 = int(ue.index.min()), int(ue.index.max())
        f0, f1 = out["fires_core_by_year"][y0], out["fires_core_by_year"][y1]
        out["embassy_trend"] = {
            "first_year": y0, "last_year": y1,
            "pm_first": r(ue.loc[y0, "pm25_core"]), "pm_last": r(ue.loc[y1, "pm25_core"]),
            "pm_change_pct": r(100 * (ue.loc[y1, "pm25_core"] / ue.loc[y0, "pm25_core"] - 1), 0),
            "fires_first": f0, "fires_last": f1, "fires_change_pct": r(100 * (f1 / f0 - 1), 0),
            "pm_min": r(ue["pm25_core"].min()), "pm_max": r(ue["pm25_core"].max()),
            "years_used": [int(y) for y in ue.index],
        }
    out["pm_core_over_base_ratio"] = r(out["pm_core_mean_main"] / out["pm_base_mean_main"], 2)

    # ---------------- lag analysis (main city, core window)
    panel = load_panel(con, cfg, main_city)
    core_df = panel[in_window(panel, p["core_window"])]
    lag = pd.concat([lag_by_wind(core_df, cfg, kind="level"), lag_by_wind(core_df, cfg, kind="change")])
    lag["series"] = main_city
    lag.to_csv(TABLE_DIR / "lag_correlations_main.csv", index=False)
    lag_full = pd.concat([lag_by_wind(panel, cfg, kind="level"), lag_by_wind(panel, cfg, kind="change")])
    lag_full.to_csv(TABLE_DIR / "lag_correlations_main_full_season.csv", index=False)
    out["lag"] = {}
    for (kind, cond), g in lag.groupby(["kind", "condition"]):
        pk = peak_lag(g)
        gi = g.set_index("lag")
        row = gi.loc[pk]
        out["lag"].setdefault(kind, {})[cond] = {
            "peak_lag": pk, "r_peak": r(row.r, 2), "ci_lo": r(row.ci_lo, 2), "ci_hi": r(row.ci_hi, 2),
            "n": int(row.n), "r_lag0": r(gi.loc[0, "r"], 2),
            "r_by_lag": {int(k): r(v, 2) for k, v in gi["r"].items()},
            "ci_excludes_zero": {int(k): bool(lo > 0 or hi < 0) for k, lo, hi in zip(gi.index, gi["ci_lo"], gi["ci_hi"])}}
    out["lag_core_n_nw_days"] = int((core_df["wind_nw"] == True).sum())  # noqa: E712
    out["lag_core_n_other_days"] = int((core_df["wind_nw"] == False).sum())  # noqa: E712

    # lag peaks for every series (all cities)
    rows = []
    for s in list(cfg["cities"]) + ["NCR mean", "Delhi (US Embassy)"]:
        pnl = load_panel(con, cfg, s)
        pnl = pnl[in_window(pnl, p["core_window"])]
        for cond, mask in (("Wind from NW/N", pnl["wind_nw"] == True), ("Other wind", pnl["wind_nw"] == False)):  # noqa: E712
            for kind, xp, yv in (("level", "f", "pm25"), ("change", "df", "d_pm25")):
                c = lag_correlations(pnl[mask], xp, yv, range(0, a["max_lag"] + 1))
                if c["r"].notna().any():
                    pk = peak_lag(c)
                    rows.append({"series": s, "kind": kind, "condition": cond, "peak_lag": pk,
                                 "r_peak": c.set_index("lag").loc[pk, "r"], "n": int(c["n"].max())})
    pd.DataFrame(rows).to_csv(TABLE_DIR / "lag_peaks_all_series.csv", index=False)

    # ---------------- main model
    m = fit_dl_model(panel, cfg)
    ct = coef_table(m)
    ct.to_csv(TABLE_DIR / "model_coefficients_main.csv", index=False)
    (TABLE_DIR / "model_summary_main.txt").write_text(str(m["res"].summary()))
    out["model"] = {
        "n": m["n"], "years": m["years"], "r2": r(m["r2"], 2), "unit": m["unit_label"],
        "cum_nw": {k: r(v, 2) if k != "p" else sig(v) for k, v in m["cum_nw"].items()},
        "cum_other": {k: r(v, 2) if k != "p" else sig(v) for k, v in m["cum_other"].items()},
        "nw_minus_other": {k: r(v, 2) if k != "p" else sig(v) for k, v in m["nw_minus_other"].items()},
        "contrib_core": {k: r(v, 1) if k != "p" else sig(v) for k, v in m["contrib_core"].items()},
        "pm_core": r(m["pm_core"]), "pm_base": r(m["pm_base"]), "spike": r(m["spike"]),
        "share_of_level_pct": {k: r(100 * v, 0) for k, v in m["share_of_level"].items()},
        "share_of_spike_pct": ({k: r(100 * v, 0) for k, v in m["share_of_spike"].items()}
                               if m["share_of_spike"] else None),
        "nw_share_core_days_pct": r(100 * m["nw_share_core_days"], 0),
    }
    coefs = ct.set_index("term")
    for name in ("ws10_ms", "blh_100m", "temp_c", "rh_pct", "diwali", "nw"):
        out["model"][f"coef_{name}"] = {"est": r(coefs.loc[name, "coef"], 1), "lo": r(coefs.loc[name, "ci_lo"], 1),
                                        "hi": r(coefs.loc[name, "ci_hi"], 1), "p": sig(coefs.loc[name, "p_value"])}
    # One-standard-deviation comparison on Oct-Nov days: fires (sustained, wind-weighted) vs weather.
    d = m["data"]
    core_m = in_window(d, p["core_window"])
    sd_f = float(d.loc[core_m, "F0"].std())
    w_nw = m["nw_share_core_days"]
    cum_avg = m["cum_other"]["est"] + w_nw * m["nw_minus_other"]["est"]
    out["sd_effects"] = {
        "fires_sd_detections": r(100 * sd_f, 0),
        "fires": r(sd_f * cum_avg, 1),
        "wind_sd_ms": r(d.loc[core_m, "ws10_ms"].std(), 2),
        "wind": r(d.loc[core_m, "ws10_ms"].std() * coefs.loc["ws10_ms", "coef"], 1),
        "blh_sd_m": r(d.loc[core_m, "blh_m"].std(), 0),
        "blh": r(d.loc[core_m, "blh_100m"].std() * coefs.loc["blh_100m", "coef"], 1),
    }
    # per-lag effects on NW days (b_k + c_k) for the coefficient chart
    res = m["res"]
    per_lag = []
    for k in range(a["dl_max_lag"] + 1):
        for cond, w in (("Other wind", {f"F{k}": 1.0}), ("Wind from NW/N", {f"F{k}": 1.0, f"F{k}:nw": 1.0})):
            L = np.array([[w.get(n, 0.0) for n in res.params.index]])
            t = res.t_test(L)
            ci = np.asarray(t.conf_int()).ravel()
            per_lag.append({"lag": k, "condition": cond, "est": float(np.asarray(t.effect).ravel()[0]),
                            "lo": float(ci[0]), "hi": float(ci[1])})
    pd.DataFrame(per_lag).to_csv(TABLE_DIR / "model_per_lag_effects.csv", index=False)
    m["data"][["date", "year", "pm25"]].assign(fitted=m["res"].fittedvalues.values).to_csv(
        TABLE_DIR / "model_fitted_main.csv", index=False)

    # ---------------- robustness
    rob = robustness(con, cfg)
    rob.to_csv(TABLE_DIR / "robustness.csv", index=False)
    ok = rob[rob["ok"]]
    pos_sig = (ok["cum_nw_lo"] > 0)
    out["robustness"] = {
        "n_specs": int(len(ok)),
        "n_nw_positive": int((ok["cum_nw"] > 0).sum()),
        "n_nw_ci_above_zero": int(pos_sig.sum()),
        "n_nw_gt_other": int((ok["cum_nw"] > ok["cum_other"]).sum()),
        "n_other_ci_above_zero": int((ok["cum_other_lo"] > 0).sum()),
        "share_level_pct_range": [r(100 * ok["share_level"].min(), 0), r(100 * ok["share_level"].max(), 0)],
        "failed_specs": rob.loc[~rob["ok"], "spec"].tolist(),
        "specs_nw_ci_not_above_zero": ok.loc[~pos_sig, "spec"].tolist(),
    }
    usm = ok[ok["series"] == "Delhi (US Embassy)"]
    if len(usm):
        u = usm.iloc[0]
        out["us_embassy"] = {"years": u["years"], "n": int(u["n"]), "cum_nw": r(u["cum_nw"], 2),
                             "cum_nw_lo": r(u["cum_nw_lo"], 2), "cum_nw_hi": r(u["cum_nw_hi"], 2),
                             "share_level_pct": r(100 * u["share_level"], 0)}

    # ---------------- data volumes for the README
    q = lambda s: con.execute(s).fetchone()[0]  # noqa: E731
    out["counts"] = {
        "stations_in_scope": q("""SELECT COUNT(DISTINCT s.station_key) FROM station_daily_pm25 s
                                  JOIN station_meta m USING (station_key)
                                  WHERE s.valid AND m.in_scope AND NOT m.supplementary"""),
        "station_hours": q("SELECT COUNT(*) FROM pm25_hourly"),
        "fire_points": q("SELECT COUNT(*) FROM fire_points"),
        "fire_points_default": q(f"SELECT COUNT(*) FROM fire_points WHERE confidence IN "
                                 f"({', '.join(repr(c) for c in cfg['fires']['default_confidence'])})"),
        "city_days": q("SELECT COUNT(*) FROM daily_pm25 WHERE meets_min"),
    }
    spd = con.execute("""SELECT city, MIN(n_stations) AS lo, MAX(n_stations) AS hi, ROUND(AVG(n_stations), 1) AS mean
                         FROM daily_pm25 WHERE meets_min GROUP BY city ORDER BY city""").df()
    out["stations_per_day"] = {row.city: {"min": int(row.lo), "max": int(row.hi), "mean": float(row.mean)}
                               for row in spd.itertuples()}
    sat = spd[spd["city"] != main_city]
    out["satellite_stations_per_day_range"] = [int(sat["lo"].min()), int(sat["hi"].max())]
    con.close()
    (ROOT / "reports" / "results.json").write_text(json.dumps(out, indent=2, default=str))
    print("[analysis] wrote reports/results.json")


if __name__ == "__main__":
    main()
