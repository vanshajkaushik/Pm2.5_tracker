"""Streamlit dashboard: crop fires upwind vs Delhi-NCR PM2.5.

Run from the repo root:  streamlit run app/app.py
Reads data/processed/pm25.duckdb (built by `make build`) when it exists; otherwise the
committed app/data/app.duckdb (`make app-db`), so a hosted copy runs straight from the repo.
"""
from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import folium
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pm25.config import DB_PATH, load_config  # noqa: E402
from src.pm25.lag import lag_correlations  # noqa: E402

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"
# Full-width charts: newer Streamlit takes width="stretch"; older versions use_container_width.
_v = tuple(int(x) for x in st.__version__.split(".")[:2])
STRETCH = {"width": "stretch"} if _v >= (1, 46) else {"use_container_width": True}
SOURCE = "Sources: CPCB via OpenAQ · NASA FIRMS VIIRS S-NPP · Open-Meteo (ERA5)"

st.set_page_config(page_title="Crop fires vs Delhi-NCR PM2.5", layout="wide")
cfg = load_config()

APP_DB = ROOT / "app" / "data" / "app.duckdb"
DB = DB_PATH if DB_PATH.exists() else APP_DB
if not DB.exists():
    st.error("Database not found. Run `make all` (or `make build` and `make app-db`) first.")
    st.stop()


@st.cache_data
def q(sql: str, params: tuple = ()) -> pd.DataFrame:
    con = duckdb.connect(str(DB), read_only=True)
    try:
        return con.execute(sql, list(params)).df()
    finally:
        con.close()


series_avail = q("SELECT series, COUNT(*) AS n FROM pm_series GROUP BY 1 ORDER BY n DESC")["series"].tolist()
years_avail = q("SELECT DISTINCT year(date) AS y FROM pm_series ORDER BY 1")["y"].astype(int).tolist()

st.title("Do crop fires in Punjab & Haryana drive winter PM2.5 in Delhi-NCR?")
st.caption("Associations, not proof of causation. Fires matter only when wind carries smoke toward the city, "
           "so every view can be split by wind sector.")

with st.sidebar:
    st.header("Filters")
    series = st.selectbox("City / series", series_avail,
                          index=series_avail.index(cfg["main_city"]) if cfg["main_city"] in series_avail else 0)
    s_years = q("SELECT DISTINCT year(date) AS y FROM pm_series WHERE series = ? ORDER BY 1", (series,))["y"].astype(int).tolist()
    year = st.selectbox("Year", s_years, index=len(s_years) - 1)
    variant = st.selectbox("Fire filter", ["n_fires", "n_fires_high", "n_fires_all", "n_fires_core"],
                           format_func={"n_fires": "Nominal + high confidence", "n_fires_high": "High confidence only",
                                        "n_fires_all": "All (incl. low)", "n_fires_core": "Punjab sub-box"}.get)
    missing = [y for y in cfg["period"]["years"] if y not in years_avail]
    if missing:
        st.info(f"No CPCB PM2.5 on OpenAQ for {', '.join(map(str, missing))}; "
                "only the 'Delhi (US Embassy)' single-station series covers those years.")

# ------------------------------------------------------------------ time series
d = q(f"""
    SELECT c.date, s.pm25, f.{variant} AS fires, w.wind_nw, w.ws10_ms, w.wd10_deg
    FROM calendar c
    LEFT JOIN pm_series s ON s.date = c.date AND s.series = ?
    LEFT JOIN daily_fires f ON f.date = c.date
    LEFT JOIN daily_weather w ON w.date = c.date
         AND w.city = (SELECT ANY_VALUE(weather_city) FROM pm_series WHERE series = ?)
    WHERE c.year = ? ORDER BY c.date""", (series, series, year))

k1, k2, k3, k4 = st.columns(4)
core = d[(d["date"].dt.strftime("%m-%d") >= cfg["period"]["core_window"][0]) &
         (d["date"].dt.strftime("%m-%d") <= cfg["period"]["core_window"][1])]
k1.metric("Oct-Nov mean PM2.5", f"{core['pm25'].mean():.0f} µg/m³" if core["pm25"].notna().any() else "no data")
k2.metric("Days with PM2.5 data", f"{d['pm25'].notna().sum()} / {len(d)}")
k3.metric("Fire detections (season)", f"{int(d['fires'].sum()):,}")
k4.metric("Share of Oct-Nov days with NW/N wind", f"{100 * core['wind_nw'].mean():.0f}%")

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.6, 0.4],
                    subplot_titles=(f"{series} daily PM2.5 (µg/m³)", "Fire detections per day, Punjab + Haryana box"))
fig.add_trace(go.Scatter(x=d["date"], y=d["pm25"], mode="lines", line=dict(color=BLUE, width=2), name="PM2.5",
                         connectgaps=False, hovertemplate="%{x|%d %b}: %{y:.0f} µg/m³<extra></extra>"), 1, 1)
nw = d[d["wind_nw"] == True]  # noqa: E712
fig.add_trace(go.Scatter(x=nw["date"], y=nw["pm25"], mode="markers", name="Day with NW/N wind",
                         marker=dict(color=ORANGE, size=8, line=dict(color="white", width=2)),
                         hovertemplate="%{x|%d %b}: NW/N wind<extra></extra>"), 1, 1)
fig.add_hline(y=60, line=dict(color=GREY, dash="dash", width=1), annotation_text="India 24-h standard", row=1, col=1)
fig.add_trace(go.Bar(x=d["date"], y=d["fires"], marker_color=ORANGE, name="Fire detections",
                     hovertemplate="%{x|%d %b}: %{y:,} detections<extra></extra>"), 2, 1)
fig.update_yaxes(title_text="µg/m³", row=1, col=1)
fig.update_yaxes(title_text="detections", row=2, col=1)
fig.update_layout(height=560, hovermode="x unified", margin=dict(t=40, b=30), legend=dict(orientation="h", y=1.08))
st.plotly_chart(fig, **STRETCH)
st.caption(SOURCE + ". Gaps in PM2.5 = days below the station minimum (not imputed).")

# ------------------------------------------------------------------ lag chart
left, right = st.columns([1, 1])
with left:
    st.subheader("Lag correlation (all available years, Oct-Nov)")
    # Lags pivoted with conditional aggregation rather than PIVOT: DuckDB >= 2.0 refuses
    # bound parameters in a statement containing PIVOT.
    lag_cols = ", ".join(f"MAX(value) FILTER (WHERE lag = {k}) AS f{k}"
                         for k in range(cfg["analysis"]["max_lag"] + 1))
    p = q(f"""
        WITH lags AS (SELECT date, {lag_cols} FROM fire_lags WHERE variant = ? GROUP BY date)
        SELECT s.pm25, w.wind_nw, lags.* EXCLUDE (date)
        FROM pm_series s JOIN lags USING (date)
        JOIN daily_weather w ON w.city = s.weather_city AND w.date = s.date
        WHERE s.series = ? AND strftime(s.date, '%m-%d') BETWEEN ? AND ?""",
          (variant, series, *cfg["period"]["core_window"]))
    lags = range(0, cfg["analysis"]["max_lag"] + 1)
    lf = go.Figure()
    for cond, mask, col in (("Wind from NW/N", p["wind_nw"] == True, ORANGE), ("Other wind", p["wind_nw"] == False, BLUE)):  # noqa: E712
        c = lag_correlations(p[mask], "f", "pm25", lags)
        lf.add_trace(go.Scatter(x=c["lag"], y=c["r"], mode="lines+markers", name=f"{cond} (n={int(c['n'].max())})",
                                line=dict(color=col, width=2), marker=dict(size=9),
                                hovertemplate="lag %{x} d: r = %{y:.2f}<extra></extra>"))
    lf.add_hline(y=0, line=dict(color=GREY, width=1))
    lf.update_layout(height=380, xaxis_title="Lag (days): fires on t-k vs PM2.5 on t",
                     yaxis_title="Spearman r", margin=dict(t=20), legend=dict(orientation="h", y=1.12))
    st.plotly_chart(lf, **STRETCH)
    st.caption("Point estimates only; see REPORT.md for bootstrap confidence intervals.")

# ------------------------------------------------------------------ fire map
with right:
    st.subheader(f"Fire detections, {year}")
    dates = d["date"].dt.date.tolist()
    rng = st.select_slider("Date range", options=dates, value=(dates[0] if len(dates) < 61 else dates[45], dates[min(75, len(dates) - 1)]),
                           format_func=lambda x: x.strftime("%d %b"))
    conf = {"n_fires": ("n", "h"), "n_fires_high": ("h",), "n_fires_all": ("l", "n", "h"), "n_fires_core": ("n", "h")}[variant]
    pts = q(f"""SELECT lat, lon, frp, date FROM fire_points
                WHERE date BETWEEN ? AND ? AND confidence IN ({','.join('?' * len(conf))})
                {'AND in_core_box' if variant == 'n_fires_core' else ''}""", (rng[0], rng[1], *conf))
    shown = pts.sample(min(len(pts), 4000), random_state=cfg["analysis"]["seed"]) if len(pts) else pts
    m = folium.Map(location=[29.9, 75.8], zoom_start=6, tiles="OpenStreetMap")
    for _, r in shown.iterrows():
        folium.CircleMarker([r.lat, r.lon], radius=2, color=ORANGE, fill=True, fill_opacity=0.6, weight=0).add_to(m)
    for city, c in cfg["cities"].items():
        folium.CircleMarker([c["lat"], c["lon"]], radius=5, color=BLUE, fill=True, fill_opacity=1,
                            tooltip=city).add_to(m)
    w, s_, e, n = cfg["fires"]["bbox"]
    folium.Rectangle([[s_, w], [n, e]], color=GREY, weight=1, fill=False, tooltip="Fire study box").add_to(m)
    st_folium(m, height=380, use_container_width=True, returned_objects=[])
    st.caption(f"{len(pts):,} detections in range" + (f" (random {len(shown):,} shown)" if len(pts) > len(shown) else "")
               + ". Blue = city centroids. " + SOURCE + ". Basemap © OpenStreetMap contributors.")
