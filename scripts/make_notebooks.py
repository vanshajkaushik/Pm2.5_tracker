"""Generate the two narrative notebooks (source of truth for their cells).

Run: python scripts/make_notebooks.py  (then `make notebooks` executes them).
Every number shown in the notebooks is computed by a code cell; markdown cells carry
no results, only explanation.
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]

SETUP = """import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import duckdb, pandas as pd, numpy as np
from IPython.display import Image, display, Markdown
from src.pm25.config import DB_PATH, FIG_DIR, TABLE_DIR, load_config
pd.set_option("display.precision", 1); pd.set_option("display.width", 140)
cfg = load_config()
con = duckdb.connect(str(DB_PATH), read_only=True)
sql = lambda s, *p: con.execute(s, list(p)).df()"""


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def eda():
    return [
        md("""
# 01 · Exploratory analysis: crop fires and Delhi-NCR PM2.5

**Question.** How much of the Oct-Nov PM2.5 spike in Delhi-NCR follows crop-fire activity upwind in
Punjab and Haryana, and with what lag?

This notebook covers data coverage, cleaning outcomes, seasonality, year-over-year peaks,
distributions and an outlier review. Modelling is in `02_modelling.ipynb`.
All tables are read from `data/processed/pm25.duckdb`, built by `make build`.
"""),
        code(SETUP),
        md("""
## 1. Coverage

City-days that meet the minimum station count. **CPCB data for 2023 and 2024 is absent from OpenAQ**
(checked against both the API and the S3 archive), so the main analysis covers the years shown here.
Nothing is imputed.
"""),
        code("""cov = sql('''SELECT series, year(date) AS year, COUNT(*) AS days FROM pm_series GROUP BY 1,2''')
cov.pivot(index="series", columns="year", values="days").fillna(0).astype(int)"""),
        code("""sql('''SELECT city, COUNT(*) AS stations, ROUND(AVG(n_stations),1) AS mean_stations_per_day
       FROM station_meta m JOIN (SELECT city, AVG(n_stations) AS n_stations FROM daily_pm25 WHERE meets_min GROUP BY 1) d USING (city)
       WHERE in_scope AND NOT supplementary GROUP BY city ORDER BY stations DESC''')"""),
        md("## 2. Cleaning outcomes\n\nEvery rule and the rows it affected (also in `reports/cleaning_report.md`)."),
        code("""sql("SELECT dataset, rule, rows_before, rows_affected, action FROM cleaning_log ORDER BY step")"""),
        md("""
## 3. Seasonality by year

Top row: Delhi daily PM2.5. Bottom row: daily fire detections in the Punjab+Haryana box. The two
are drawn on separate axes on purpose; one dual-axis chart would let the scale choice manufacture
a visual match.
"""),
        code("""display(Image(FIG_DIR / "fig1_season_by_year.png"))"""),
        md("## 4. Year-over-year comparison"),
        code("""s = pd.read_csv(TABLE_DIR / "season_summary.csv")
s[s.series == cfg["main_city"]][["year", "pm25_baseline", "pm25_core", "peak_7d_mean", "peak_7d_center",
                                  "days_core", "fires_core", "peak_fire_day"]]"""),
        code("""display(Image(FIG_DIR / "fig2_year_over_year.png"))"""),
        code("""f = sql('''SELECT year(date) AS year, SUM(n_fires) AS fires_oct_nov FROM daily_fires
          WHERE strftime(date,'%m-%d') BETWEEN ? AND ? GROUP BY 1 ORDER BY 1''', *cfg["period"]["core_window"])
f["change_vs_first_year_pct"] = 100 * (f.fires_oct_nov / f.fires_oct_nov.iloc[0] - 1)
f"""),
        md("""
Fire detections are available for every configured year (including 2023-2024), so the trend in
burning can be described even where PM2.5 is missing.
"""),
        md("## 5. Distributions"),
        code("""display(Image(FIG_DIR / "fig3_distributions.png"))"""),
        code("""d = sql("SELECT series AS city, month(date) AS month, pm25 FROM pm_series WHERE series IN (SELECT UNNEST(?))", list(cfg["cities"]))
d.groupby(["city", "month"])["pm25"].describe(percentiles=[.5, .9])[["count", "mean", "50%", "90%", "max"]].round(0)"""),
        md("""
## 6. Outlier review

The highest city-days. Each is checked against Diwali (firecrackers), the fire count two days
earlier and the wind. These days are **kept**: they are real readings from several stations, not
instrument errors. Instrument errors were removed at the hourly level (values > 1000 µg/m³,
non-positive values, stuck sensors).
"""),
        code("""diw = pd.to_datetime(cfg["analysis"]["diwali_dates"])
top = sql('''SELECT p.city, p.date, ROUND(p.pm25_mean) AS pm25, p.n_stations, f.n_fires AS fires_same_day,
                    l.value AS fires_2d_before, ROUND(w.wd10_deg) AS wind_dir, ROUND(w.ws10_ms,1) AS wind_ms, w.wind_nw
             FROM daily_pm25 p JOIN daily_fires f USING (date)
             JOIN fire_lags l ON l.date = p.date AND l.variant = 'n_fires' AND l.lag = 2
             JOIN daily_weather w ON w.city = p.city AND w.date = p.date
             WHERE p.meets_min ORDER BY p.pm25_mean DESC LIMIT 12''')
top["days_from_diwali"] = [int(min((pd.Timestamp(d) - diw).days, key=abs)) for d in top.date]
top"""),
        code("""hi = sql('''SELECT year(date) AS year, COUNT(*) AS station_days, MAX(pm25_mean) AS max_station_day
            FROM station_daily_pm25 WHERE valid AND pm25_mean > 500 GROUP BY 1 ORDER BY 1''')
print("Station-days with daily mean above 500 µg/m³, by year:"); hi"""),
        md("## 7. Wind regime\n\nShare of days with a daily vector-mean wind from the NW/N sector, by month (Delhi)."),
        code("""w = sql('''SELECT year(date) AS year, month(date) AS month, AVG(CAST(wind_nw AS INT)) AS share_nw,
                  AVG(ws10_ms) AS mean_wind_ms, AVG(blh_m) AS mean_blh_m
           FROM daily_weather WHERE city = ? GROUP BY 1,2 ORDER BY 1,2''', cfg["main_city"])
w.pivot(index="year", columns="month", values="share_nw").round(2)"""),
        code("""w.groupby("month")[["mean_wind_ms", "mean_blh_m"]].mean().round(1)"""),
        md("""
**What EDA suggests (to be tested in 02):** PM2.5 and fire counts both rise from October and peak
in early-to-mid November. Winds weaken and the boundary layer gets shallower at the same time, so
meteorology alone also pushes PM2.5 up. That shared timing is why the lag analysis and the model
must control for weather and season before attributing anything to fires.
"""),
        code("con.close()"),
    ]


def modelling():
    return [
        md("""
# 02 · Lag analysis and distributed-lag model

Method:
1. **Lag correlations** (Spearman, lags 0-7 days, Oct 1 - Nov 30), split by the wind sector on
   the PM2.5 day. Computed on levels and on day-to-day changes. Changes remove the shared
   seasonal rise that inflates level correlations.
2. **Distributed-lag OLS**: PM2.5 on fires at lags 0-5, each interacted with an NW/N-wind flag,
   with controls for wind speed, temperature, humidity, boundary-layer height, day-of-week,
   Diwali and year fixed effects. Newey-West (HAC) standard errors computed within each season.
3. **Robustness** across fire filters, date windows, specifications and cities.

Everything here is an *association*. See the caveats at the end.
"""),
        code(SETUP + "\nres = json.loads((ROOT / 'reports' / 'results.json').read_text())"),
        md("## 1. Lag correlations"),
        code("""display(Image(FIG_DIR / "fig4_lag_correlation.png"))"""),
        code("""lag = pd.read_csv(TABLE_DIR / "lag_correlations_main.csv")
lag.pivot_table(index="lag", columns=["kind", "condition"], values="r").round(2)"""),
        code("""for kind in ("level", "change"):
    for cond in ("Wind from NW/N", "Other wind"):
        L = res["lag"][kind][cond]
        print(f"{kind:6s} | {cond:15s}: peak at lag {L['peak_lag']} d, r = {L['r_peak']} "
              f"(95% CI {L['ci_lo']} to {L['ci_hi']}, n = {L['n']})")"""),
        code("""pd.read_csv(TABLE_DIR / "lag_peaks_all_series.csv").pivot_table(
    index="series", columns=["kind", "condition"], values=["peak_lag", "r_peak"]).round(2)"""),
        md("## 2. Distributed-lag regression (Delhi)"),
        code("""print((TABLE_DIR / "model_summary_main.txt").read_text())"""),
        code("""ct = pd.read_csv(TABLE_DIR / "model_coefficients_main.csv")
ct[~ct.term.str.startswith("C(dow)")].round(3)"""),
        code("""display(Image(FIG_DIR / "fig5_model_lag_effects.png"))"""),
        md("### Plain-language interpretation (numbers generated from the fitted model)"),
        code("""m = res["model"]
fmt = lambda d: f"{d['est']} (95% CI {d['lo']} to {d['hi']})"
display(Markdown(f'''
- **Cumulative fire effect, NW/N-wind days:** {fmt(m["cum_nw"])} µg/m³ per extra {m["unit"]} sustained over lags 0-{res["config"]["dl_max_lag"]}.
- **Cumulative fire effect, other-wind days:** {fmt(m["cum_other"])} µg/m³.
- **Difference (NW/N minus other):** {fmt(m["nw_minus_other"])} µg/m³, p = {m["nw_minus_other"]["p"]:.3f}.
- **Wind speed:** each extra 1 m/s of mean 10 m wind goes with {fmt(m["coef_ws10_ms"])} µg/m³.
- **Boundary layer:** each extra 100 m of mean mixing height goes with {fmt(m["coef_blh_100m"])} µg/m³.
- **Diwali (day and the day after):** {fmt(m["coef_diwali"])} µg/m³.
- n = {m["n"]} city-days, years {m["years"]}, R² = {m["r2"]}.
'''))"""),
        md("""
### How much of the spike is fire-associated?

The model-implied fire-associated PM2.5 on an Oct-Nov day is Σₖ (βₖ + γₖ·NWₜ)·Fₜ₋ₖ: the PM2.5 the
model attributes to observed fires against a counterfactual of zero fires, holding weather fixed.
Averaged over Oct-Nov days and divided by mean Oct-Nov PM2.5 it is a *share of the level*. Divided
by the spike (Oct-Nov mean minus September mean) it is a *share of the spike*. The CI comes from
the HAC covariance (a linear combination of coefficients).
"""),
        code("""print(f"Mean Oct-Nov PM2.5 in model sample: {m['pm_core']} µg/m³; September baseline: {m['pm_base']}; spike: {m['spike']}")
print(f"Fire-associated PM2.5 (Oct-Nov mean): {fmt(m['contrib_core'])} µg/m³")
print(f"Share of Oct-Nov level: {m['share_of_level_pct']['est']}% (95% CI {m['share_of_level_pct']['lo']}-{m['share_of_level_pct']['hi']}%)")
if m['share_of_spike_pct']:
    print(f"Share of spike over September: {m['share_of_spike_pct']['est']}% (95% CI {m['share_of_spike_pct']['lo']}-{m['share_of_spike_pct']['hi']}%)")"""),
        md("### Residual diagnostics: why HAC errors are needed"),
        code("""from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.stattools import acf
fit = pd.read_csv(TABLE_DIR / "model_fitted_main.csv", parse_dates=["date"])
fit["resid"] = fit.pm25 - fit.fitted
print("Durbin-Watson:", round(durbin_watson(fit.resid), 2), "(2 = no autocorrelation; <2 = positive)")
ac = [np.mean([acf(g.resid, nlags=7)[k] for _, g in fit.groupby("year") if len(g) > 20]) for k in range(8)]
pd.Series(ac, name="mean within-season residual ACF").round(2).to_frame().T"""),
        md("## 3. Robustness"),
        code("""rob = pd.read_csv(TABLE_DIR / "robustness.csv")
cols = ["group", "spec", "years", "n", "cum_nw", "cum_nw_lo", "cum_nw_hi", "cum_other", "cum_other_lo", "cum_other_hi", "share_level"]
rob[rob.ok][cols].assign(share_level=lambda d: (100 * d.share_level).round(0)).round(2)"""),
        code("""display(Image(FIG_DIR / "fig6_robustness.png"))
R = res["robustness"]
print(f"NW/N cumulative effect positive in {R['n_nw_positive']}/{R['n_specs']} specs; 95% CI above zero in {R['n_nw_ci_above_zero']}/{R['n_specs']}.")
print(f"NW/N effect larger than other-wind effect in {R['n_nw_gt_other']}/{R['n_specs']} specs.")
print(f"Fire-associated share of Oct-Nov PM2.5 ranges {R['share_level_pct_range'][0]}% to {R['share_level_pct_range'][1]}% across specs.")
print("Specs that could not be estimated:", R["failed_specs"] or "none")"""),
        md("""
## 4. Caveats (see REPORT.md for the full list)

- **Correlation, not causation.** Fires, stagnant weather and the festival season all arrive
  together. Controls and year fixed effects reduce the confounding but cannot remove it. No
  source-apportionment (chemical tracer) data is used.
- **Wind on the PM2.5 day stands in for transport.** Smoke travels over 1-3 days along paths
  that surface wind at one point does not capture.
- **Satellite detection** misses fires under cloud or smoke and fires that burn between the
  ~01:30 and ~13:30 overpasses. Counts are an index of activity, not a full inventory.
"""),
        code("con.close()"),
    ]


def write(name, cells):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, ROOT / "notebooks" / name)


if __name__ == "__main__":
    write("01_eda.ipynb", eda())
    write("02_modelling.ipynb", modelling())
    print("notebooks written")
