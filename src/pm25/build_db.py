"""Clean raw data, load it into DuckDB, and build the daily tables with the SQL in /sql.

Outputs:
  data/processed/pm25.duckdb
  reports/cleaning_report.md   (every rule with rows affected)
"""
from __future__ import annotations

import json
from datetime import date, timedelta

import duckdb
import pandas as pd

from .cleaning import CleaningLog, clean_fires, clean_hourly_pm25, clean_weather, parse_station_name
from .config import DB_PATH, RAW, ROOT, SQL_DIR, load_config, season_bounds


def run_sql(con: duckdb.DuckDBPyConnection, name: str, **params) -> None:
    sql = (SQL_DIR / name).read_text()
    if params:
        sql = sql.format(**params)
    con.execute(sql)


# --------------------------------------------------------------------------- stations
def build_station_meta(cfg: dict) -> tuple[pd.DataFrame, dict[int, str], pd.DataFrame]:
    meta = json.loads((RAW / "openaq" / "locations.json").read_text())
    cities = list(cfg["cities"])
    provs = set(cfg["openaq"]["providers"])
    supp = set(cfg["openaq"]["supplementary_location_ids"])
    rows = []
    for l in meta["results"]:
        if l["provider"]["name"] not in provs and l["id"] not in supp:
            continue
        if l["id"] in supp:
            key, p = f"Delhi|usembassy{l['id']}|AIRNOW", {"city": "Delhi", "site": l["name"], "agency": "AIRNOW"}
        else:
            p = parse_station_name(l["name"], cities)
            key = f"{p['city']}|{p['base']}|{p['agency']}"
        lic = "; ".join(x.get("name", "") for x in (l.get("licenses") or [])) or None
        rows.append({
            "location_id": l["id"], "station_key": key, "name": l["name"], "city": p["city"],
            "site": p["site"], "agency": p["agency"], "provider": l["provider"]["name"],
            "lat": l["coordinates"]["latitude"], "lon": l["coordinates"]["longitude"],
            "last": (l.get("datetimeLast") or {}).get("utc") or "", "supplementary": l["id"] in supp,
            "licence": lic,
        })
    loc = pd.DataFrame(rows)
    loc_to_key = dict(zip(loc["location_id"], loc["station_key"]))
    # one row per station: take attributes from the most recently active location id
    st = (loc.sort_values("last").groupby("station_key")
          .agg(city=("city", "last"), site=("site", "last"), agency=("agency", "last"),
               provider=("provider", "last"), lat=("lat", "last"), lon=("lon", "last"),
               location_ids=("location_id", lambda s: ",".join(map(str, sorted(s)))),
               supplementary=("supplementary", "max"),
               licence=("licence", lambda s: "; ".join(sorted({x for x in s if x})) or None))
          .reset_index())
    st["in_scope"] = st["city"].isin(cities)
    st = st[["station_key", "city", "site", "agency", "provider", "lat", "lon",
             "location_ids", "in_scope", "supplementary", "licence"]]
    return st, loc_to_key, loc


# --------------------------------------------------------------------------- loaders
def read_openaq_raw(con: duckdb.DuckDBPyConnection, log: CleaningLog) -> pd.DataFrame:
    glob = str(RAW / "openaq" / "records" / "**" / "*.csv.gz")
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE oaq_raw AS
        SELECT * FROM read_csv('{glob}', union_by_name=true, header=true,
                               all_varchar=true, filename=false)
    """)
    total = con.execute("SELECT COUNT(*) FROM oaq_raw").fetchone()[0]
    n_other = con.execute("SELECT COUNT(*) FROM oaq_raw WHERE parameter <> 'pm25'").fetchone()[0]
    log.add("pm25_hourly", "rows in downloaded archive files (all pollutants)", total, 0, "input")
    log.add("pm25_hourly", "parameter is not PM2.5 (other pollutants in same files)", total, n_other, "dropped")
    df = con.execute("""
        SELECT CAST(location_id AS INTEGER) AS location_id, sensors_id, datetime,
               parameter, units, value
        FROM oaq_raw WHERE parameter = 'pm25'
    """).df()
    con.execute("DROP TABLE oaq_raw")
    return df


def read_firms_raw(cfg: dict) -> pd.DataFrame:
    files = sorted((RAW / "firms").glob(f"{cfg['fires']['product']}_*.csv"))
    if not files:
        raise SystemExit("No FIRMS files in data/raw/firms. Run `make download` with FIRMS_MAP_KEY set.")
    frames = [pd.read_csv(f, dtype={"acq_time": int}) for f in files]
    return pd.concat([f for f in frames if len(f)], ignore_index=True)


def read_weather_raw(cfg: dict) -> pd.DataFrame:
    frames = []
    for city in cfg["cities"]:
        for year in cfg["period"]["years"]:
            p = RAW / "weather" / f"{city}_{year}.json"
            if not p.exists():
                raise SystemExit(f"Missing {p}. Run `make download`.")
            h = json.loads(p.read_text())["hourly"]
            d = pd.DataFrame(h)
            d["city"] = city
            frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["time"] = pd.to_datetime(df["time"])
    return df[["city", "time"] + cfg["weather"]["hourly_vars"]]


def calendar_frame(cfg: dict) -> pd.DataFrame:
    days = []
    for y in cfg["period"]["years"]:
        s, e = season_bounds(cfg, y)
        days += [(s + timedelta(days=i), y) for i in range((e - s).days + 1)]
    return pd.DataFrame(days, columns=["date", "year"])


# --------------------------------------------------------------------------- report
def write_cleaning_report(log: CleaningLog, con: duckdb.DuckDBPyConnection, cfg: dict) -> None:
    c = cfg["cleaning"]
    sd = con.execute("""
        SELECT COUNT(*) AS station_days, SUM(CASE WHEN NOT valid THEN 1 ELSE 0 END) AS invalid
        FROM station_daily_pm25 s JOIN station_meta m USING (station_key)
        WHERE m.in_scope AND NOT m.supplementary
    """).fetchone()
    log.add("station_daily_pm25", f"station-day with < {c['min_hours_per_station_day']} valid hours (outage / partial day)",
            sd[0], sd[1], "excluded from city mean")
    cd = con.execute("SELECT COUNT(*), SUM(CASE WHEN NOT meets_min THEN 1 ELSE 0 END) FROM daily_pm25").fetchone()
    log.add("daily_pm25", "city-day below minimum station count", cd[0], cd[1], "excluded from analysis")
    oos = con.execute("SELECT COUNT(*) FROM station_meta WHERE NOT in_scope").fetchone()[0]
    nst = con.execute("SELECT COUNT(*) FROM station_meta").fetchone()[0]
    log.add("station_meta", "station outside the five study cities (e.g. Greater Noida, Manesar)", nst, oos,
            "kept in station_meta, excluded from city means")

    cov = con.execute("""
        SELECT city, c.year, COUNT(*) FILTER (WHERE meets_min) AS days_used,
               ROUND(AVG(n_stations) FILTER (WHERE meets_min), 1) AS mean_stations
        FROM calendar c LEFT JOIN daily_pm25 p USING (date)
        WHERE city IS NOT NULL GROUP BY city, c.year ORDER BY city, c.year
    """).df()
    years = cfg["period"]["years"]
    cov_w = cov.pivot(index="city", columns="year", values="days_used").reindex(columns=years).fillna(0).astype(int)
    st = con.execute("""
        SELECT m.city, COUNT(*) AS station_keys,
               COUNT(*) FILTER (WHERE d.n > 0) AS with_valid_days_in_period,
               SUM(CASE WHEN location_ids LIKE '%,%' THEN 1 ELSE 0 END) AS merged_from_several_ids
        FROM station_meta m
        LEFT JOIN (SELECT station_key, COUNT(*) FILTER (WHERE valid) AS n FROM station_daily_pm25 GROUP BY 1) d USING (station_key)
        WHERE in_scope AND NOT supplementary GROUP BY m.city ORDER BY m.city
    """).df()

    mins = ", ".join(f"{k}: {v}" for k, v in c["min_stations_per_city_day"].items())
    lines = [
        "# Cleaning report",
        "",
        "_Generated by `src/pm25/build_db.py`. Do not edit by hand._",
        "",
        "## Rules and rows affected",
        "",
        log.to_frame().to_markdown(index=False),
        "",
        "## Parameters",
        "",
        f"- Valid PM2.5 range: ({c['min_valid_ugm3']}, {c['max_valid_ugm3']}] µg/m³",
        f"- Stuck-sensor rule: ≥ {c['flatline_hours']} identical consecutive hourly values",
        f"- Station-day completeness: ≥ {c['min_hours_per_station_day']} of 24 hours",
        f"- Minimum stations per city-day: {mins}. Delhi has 30+ stations, so 5 guards against a"
        " city mean driven by one or two sites; the satellite cities have only 1-4 stations, so"
        " requiring more would remove them entirely (tested in robustness).",
        "",
        "## Stations per city (after merging duplicate OpenAQ location ids)",
        "",
        st.to_markdown(index=False),
        "",
        "## City-days available for analysis (meets minimum station count)",
        "",
        "Zero means no data. CPCB data for 2023-2024 is not available on OpenAQ (verified"
        " against both the API and the S3 archive); those years are not imputed.",
        "",
        cov_w.to_markdown(),
        "",
    ]
    (ROOT / "reports" / "cleaning_report.md").write_text("\n".join(lines))


# --------------------------------------------------------------------------- main
def main() -> None:
    cfg = load_config()
    log = CleaningLog()
    if DB_PATH.exists():
        DB_PATH.unlink()
    con = duckdb.connect(str(DB_PATH))
    run_sql(con, "00_schema.sql")

    cal = calendar_frame(cfg)
    con.execute("INSERT INTO calendar SELECT * FROM cal")

    st, loc_to_key, loc = build_station_meta(cfg)
    con.execute("INSERT INTO station_meta SELECT * FROM st")
    loc.to_csv(ROOT / "reports" / "tables" / "station_location_map.csv", index=False)

    raw_pm = read_openaq_raw(con, log)
    pm = clean_hourly_pm25(raw_pm, loc_to_key, cfg, log)
    con.execute("INSERT INTO pm25_hourly SELECT station_key, hour_start, date, pm25, n_sources FROM pm")
    del raw_pm

    fires = clean_fires(read_firms_raw(cfg), cfg, log)
    con.execute("INSERT INTO fire_points SELECT * FROM fires")

    wx = clean_weather(read_weather_raw(cfg), log)
    con.execute(f"INSERT INTO weather_hourly SELECT city, time, {', '.join(cfg['weather']['hourly_vars'])} FROM wx")

    c, a = cfg["cleaning"], cfg["analysis"]
    mins = {k: v for k, v in c["min_stations_per_city_day"].items() if k != "default"}
    run_sql(con, "10_station_daily_pm25.sql", min_hours=c["min_hours_per_station_day"])
    run_sql(con, "20_daily_pm25.sql",
            min_station_values=", ".join(f"('{k}', {v})" for k, v in mins.items()),
            default_min=c["min_stations_per_city_day"]["default"])
    conf = ", ".join(f"'{x}'" for x in cfg["fires"]["default_confidence"])
    run_sql(con, "30_daily_fires.sql", default_conf=conf)
    run_sql(con, "40_daily_weather.sql", nw_lo=a["nw_sector_deg"][0], nw_hi=a["nw_sector_deg"][1],
            wide_lo=a["wide_sector_deg"][0], wide_hi=a["wide_sector_deg"][1])
    run_sql(con, "50_analysis_panel.sql", max_lag=a["max_lag"])
    run_sql(con, "60_pm_series.sql", main_city=cfg["main_city"], ncr_min_cities=a["ncr_min_cities"])

    write_cleaning_report(log, con, cfg)
    log_df = log.to_frame().reset_index(names="step")
    con.execute("CREATE OR REPLACE TABLE cleaning_log AS SELECT * FROM log_df")
    for t in ("station_meta", "pm25_hourly", "station_daily_pm25", "daily_pm25", "fire_points",
              "daily_fires", "daily_weather", "analysis_panel"):
        print(f"[db] {t:20s} {con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]:>9,d} rows")
    con.close()


if __name__ == "__main__":
    main()
