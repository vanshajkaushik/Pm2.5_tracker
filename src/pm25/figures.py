"""Static figures for REPORT.md / README.md (PNG, reports/figures/).

Colour follows the entity everywhere: PM2.5 = blue, fires = orange; for wind conditions
NW/N = orange (the smoke-carrying case), other = blue. Never two y-axes on one plot.
"""
from __future__ import annotations

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .config import DB_PATH, FIG_DIR, TABLE_DIR, load_config  # noqa: E402

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
TEXT, TEXT2 = "#191919", "#666666"
SOURCE = ("Sources: CPCB stations via OpenAQ; NASA FIRMS VIIRS S-NPP (375 m); "
          "Open-Meteo (ERA5). Analysis: this repository.")

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": "#ececec",
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 2,
})


def _finish(fig, name: str, note: str = "") -> None:
    import textwrap
    width = int(fig.get_figwidth() * 17)
    txt = textwrap.fill(SOURCE + (" " + note if note else ""), width)
    fig.text(0.01, 0.005, txt, fontsize=7.5, color=TEXT2, ha="left", va="bottom")
    fig.savefig(FIG_DIR / name, bbox_inches="tight")
    plt.close(fig)


def fig_season_small_multiples(con, cfg) -> None:
    city = cfg["main_city"]
    pm = con.execute("SELECT date, pm25 FROM pm_series WHERE series = ? ORDER BY date", [city]).df()
    fires = con.execute("SELECT date, n_fires FROM daily_fires ORDER BY date").df()
    pm["date"], fires["date"] = pd.to_datetime(pm["date"]), pd.to_datetime(fires["date"])
    years = sorted(pm["date"].dt.year.unique())
    fig, axes = plt.subplots(2, len(years), figsize=(2.9 * len(years), 5.2), sharey="row",
                             gridspec_kw={"height_ratios": [1.4, 1]})
    axes = np.atleast_2d(axes)
    for j, y in enumerate(years):
        p = pm[pm["date"].dt.year == y].set_index("date").asfreq("D")   # gaps stay gaps
        f = fires[fires["date"].dt.year == y]
        a0, a1 = axes[0, j], axes[1, j]
        a0.plot(p.index, p["pm25"], color=BLUE, lw=1.6)
        a0.axhline(60, color=GREY, lw=1, ls="--")
        a0.set_title(str(y))
        a1.bar(f["date"], f["n_fires"], width=1.0, color=ORANGE, edgecolor="white", linewidth=0.3)
        for a in (a0, a1):
            a.set_xlim(pd.Timestamp(f"{y}-{cfg['period']['start_mmdd']}") - pd.Timedelta(days=2),
                       pd.Timestamp(f"{y}-{cfg['period']['end_mmdd']}") + pd.Timedelta(days=2))
            a.xaxis.set_major_locator(mdates.MonthLocator())
            a.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        if j == 0:
            a0.set_ylabel(f"{city} PM2.5\n(daily mean, µg/m³)")
            a1.set_ylabel("Fire detections\nper day (Punjab+Haryana)")
        if j == len(years) - 1:
            a0.text(1.0, 60, " 24-h\n standard\n (60)", transform=a0.get_yaxis_transform(), fontsize=7.5,
                    color=TEXT2, va="center", ha="left")
    fig.suptitle(f"{city} daily PM2.5 (top) and upwind crop-fire detections (bottom), Sep-Dec of each year",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    _finish(fig, "fig1_season_by_year.png", "Gaps = days below the station-count minimum (not imputed).")


def fig_yoy_peaks(con, cfg) -> None:
    s = pd.read_csv(TABLE_DIR / "season_summary.csv")
    city = cfg["main_city"]
    years = cfg["period"]["years"]
    min_days = cfg["analysis"]["min_core_days_for_yoy"]
    allf = con.execute("""SELECT year(date) AS year, SUM(n_fires) AS n FROM daily_fires
                          WHERE strftime(date,'%m-%d') BETWEEN ? AND ? GROUP BY 1 ORDER BY 1""",
                       cfg["period"]["core_window"]).df().set_index("year").reindex(years)
    series = [(city, f"{city} CPCB city mean", BLUE, -0.2), ("Delhi (US Embassy)", "US Embassy monitor (1 station)", AQUA, 0.2)]
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(11.5, 4))
    x = np.arange(len(years))
    for key, label, colr, off in series:
        d = s[s["series"] == key].set_index("year").reindex(years)
        ok = d["days_core"] >= min_days
        a0.bar(x[ok.values] + off, d.loc[ok, "pm25_core"], 0.38, color=colr, label=label, edgecolor="white")
        for xi, (y, row) in zip(x, d.iterrows()):
            if pd.isna(row["days_core"]):
                a0.text(xi + off, 4, "no\ndata", ha="center", va="bottom", fontsize=7, color=TEXT2)
            elif row["days_core"] < min_days:
                a0.text(xi + off, 4, f"{int(row['days_core'])} d\nonly", ha="center", va="bottom", fontsize=7, color=TEXT2)
    a0.axhline(60, color=GREY, lw=1, ls="--")
    a0.set_xticks(x, years)
    a0.set_ylabel("Oct-Nov mean PM2.5 (µg/m³)")
    a0.set_title("Delhi Oct-Nov PM2.5 by year")
    a0.legend(fontsize=8, loc="upper left", ncol=2)
    a0.set_ylim(0, max(a0.get_ylim()[1], 230))
    a1.bar([str(y) for y in years], allf["n"], color=ORANGE, edgecolor="white")
    a1.set_ylabel("Detections, Oct 1 - Nov 30")
    a1.set_title("Crop-fire detections by year (Punjab+Haryana)")
    a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _finish(fig, "fig2_year_over_year.png",
            f"Bars shown only for years with >= {min_days} of 61 Oct-Nov days. Dashed = India 24-h standard (60).")


def fig_distributions(con, cfg) -> None:
    d = con.execute("""SELECT series AS city, month(date) AS m, pm25 FROM pm_series
                       WHERE series IN (SELECT UNNEST(?))""", [list(cfg["cities"])]).df()
    months = {9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}
    cities = [c for c in cfg["cities"] if c in d["city"].unique()]
    fig, axes = plt.subplots(1, len(cities), figsize=(2.6 * len(cities), 3.6), sharey=True)
    for a, c in zip(np.atleast_1d(axes), cities):
        sub = [d[(d.city == c) & (d.m == m)]["pm25"].values for m in months]
        bp = a.boxplot(sub, tick_labels=list(months.values()), widths=0.55, patch_artist=True,
                       flierprops={"marker": "o", "markersize": 3, "markerfacecolor": GREY, "markeredgecolor": "none"},
                       medianprops={"color": TEXT, "lw": 1.5})
        for b in bp["boxes"]:
            b.set(facecolor=BLUE, alpha=0.35, edgecolor=BLUE)
        a.set_title(c)
    np.atleast_1d(axes)[0].set_ylabel("Daily PM2.5 (µg/m³)")
    fig.suptitle("Distribution of daily PM2.5 by month and city (all available years)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    _finish(fig, "fig3_distributions.png", "Box = IQR, whiskers = 1.5 IQR, dots = outlier days.")


def fig_lag(cfg) -> None:
    lag = pd.read_csv(TABLE_DIR / "lag_correlations_main.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    off = {"Wind from NW/N": -0.12, "Other wind": 0.12}
    col = {"Wind from NW/N": ORANGE, "Other wind": BLUE}
    titles = {"level": "A. Levels: PM2.5 on day t vs fires on day t-k",
              "change": "B. Day-to-day changes: ΔPM2.5 on t vs Δfires on t-k"}
    for ax, kind in zip(axes, ("level", "change")):
        for cond in ("Wind from NW/N", "Other wind"):
            g = lag[(lag["condition"] == cond) & (lag["kind"] == kind)]
            n = int(g["n"].max())
            ax.errorbar(g["lag"] + off[cond], g["r"], yerr=[g["r"] - g["ci_lo"], g["ci_hi"] - g["r"]],
                        color=col[cond], marker="o", ms=7, lw=2, capsize=3, label=f"{cond} (n≈{n} days)")
        ax.axhline(0, color=TEXT2, lw=1)
        ax.set_xticks(range(0, int(lag["lag"].max()) + 1))
        ax.set_xlabel("Lag k (days)")
        ax.set_title(titles[kind], fontsize=10)
    axes[0].set_ylabel("Spearman correlation")
    axes[0].legend(fontsize=9, loc="lower right")
    w = [pd.Timestamp(f"2000-{x}").strftime("%b %-d") for x in cfg["period"]["core_window"]]
    fig.suptitle(f"{cfg['main_city']}: fire-PM2.5 correlation by lag and wind sector ({w[0]} - {w[1]}, all years)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    _finish(fig, "fig4_lag_correlation.png",
            "Bars: 95% moving-block bootstrap CI (7-day blocks). Panel A is inflated by the shared seasonal rise; panel B removes it.")


def fig_model_effects(cfg) -> None:
    import json
    from .config import ROOT
    e = pd.read_csv(TABLE_DIR / "model_per_lag_effects.csv")
    m = json.loads((ROOT / "reports" / "results.json").read_text())["model"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [2.2, 1]})
    off = {"Wind from NW/N": -0.12, "Other wind": 0.12}
    col = {"Wind from NW/N": ORANGE, "Other wind": BLUE}
    for cond in ("Wind from NW/N", "Other wind"):
        g = e[e["condition"] == cond]
        ax.errorbar(g["lag"] + off[cond], g["est"], yerr=[g["est"] - g["lo"], g["hi"] - g["est"]],
                    color=col[cond], marker="o", ms=7, lw=0, elinewidth=2, capsize=3, label=cond)
    ax.axhline(0, color=TEXT2, lw=1)
    ax.set_xlabel("Lag k (days)")
    ax.set_ylabel("Change in PM2.5 (µg/m³)\nper 100 fire detections")
    ax.set_title("A. Effect at each lag (individually imprecise)", fontsize=10)
    ax.legend(fontsize=9, loc="upper left")
    for i, (cond, key) in enumerate((("Wind from NW/N", "cum_nw"), ("Other wind", "cum_other"))):
        c = m[key]
        ax2.bar(i, c["est"], 0.6, color=col[cond], edgecolor="white")
        ax2.errorbar(i, c["est"], yerr=[[c["est"] - c["lo"]], [c["hi"] - c["est"]]], color=TEXT, capsize=4, lw=1.5)
        ax2.text(i, c["hi"] + 0.15, f"{c['est']:.1f}", ha="center", va="bottom", fontsize=9, color=TEXT)
    ax2.set_ylim(min(0, m["cum_other"]["lo"], m["cum_nw"]["lo"]) * 1.2,
                 max(m["cum_nw"]["hi"], m["cum_other"]["hi"]) * 1.2)
    ax2.set_xticks([0, 1], ["Wind from\nNW/N", "Other\nwind"])
    ax2.axhline(0, color=TEXT2, lw=1)
    ax2.set_ylabel("µg/m³ per 100 detections/day,\nsustained over lags 0-%d" % cfg["analysis"]["dl_max_lag"])
    ax2.set_title("B. Cumulative effect (sum of lags)", fontsize=10)
    fig.suptitle(f"{cfg['main_city']}: distributed-lag effect of upwind fires on PM2.5, by wind sector on the PM2.5 day",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    _finish(fig, "fig5_model_lag_effects.png",
            "95% CI, Newey-West HAC within season. Controls: wind speed, temperature, RH, boundary-layer height, weekday, Diwali, year FE.")


def fig_robustness() -> None:
    r = pd.read_csv(TABLE_DIR / "robustness.csv")
    r = r[r["ok"]].iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.36 * len(r) + 1.4))
    y = np.arange(len(r))
    ax.errorbar(100 * r["share_level"], y, xerr=[100 * (r["share_level"] - r["share_level_lo"]),
                                                   100 * (r["share_level_hi"] - r["share_level"])],
                fmt="o", color=ORANGE, ms=6, elinewidth=2, capsize=2)
    ax.axvline(0, color=TEXT2, lw=1)
    base = 100 * r.loc[r["spec"] == "Baseline", "share_level"]
    if len(base):
        ax.axvline(base.iloc[0], color=GREY, lw=1, ls="--")
    ax.set_yticks(y, [f"{s}  [{g}]" for s, g in zip(r["spec"], r["group"])], fontsize=8.5)
    ax.set_xlabel("Fire-associated share of Oct-Nov mean PM2.5 (%), model-implied")
    ax.set_title("Robustness: fire-associated share across filters, windows, specifications and cities")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _finish(fig, "fig6_robustness.png", "95% CI. Dashed line = baseline specification.")


def main() -> None:
    cfg = load_config()
    con = duckdb.connect(str(DB_PATH), read_only=True)
    fig_season_small_multiples(con, cfg)
    fig_yoy_peaks(con, cfg)
    fig_distributions(con, cfg)
    con.close()
    fig_lag(cfg)
    fig_model_effects(cfg)
    fig_robustness()
    print("[figures] wrote", ", ".join(sorted(p.name for p in FIG_DIR.glob("*.png"))))


if __name__ == "__main__":
    main()
