"""Cleaning rules for PM2.5, fire and weather data.

Every rule is a small pure function over a DataFrame so it can be unit tested, and every
rule application is recorded in a CleaningLog (rows before, rows affected) which is
written to reports/cleaning_report.md.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

UGM3 = "µg/m³"


# --------------------------------------------------------------------------- logging
@dataclass
class CleaningLog:
    rows: list[dict] = field(default_factory=list)

    def add(self, dataset: str, rule: str, before: int, affected: int, action: str) -> None:
        self.rows.append(
            {"dataset": dataset, "rule": rule, "rows_before": int(before),
             "rows_affected": int(affected), "action": action}
        )

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=["dataset", "rule", "rows_before", "rows_affected", "action"])


def _drop(df: pd.DataFrame, mask: pd.Series, log: CleaningLog, dataset: str, rule: str) -> pd.DataFrame:
    log.add(dataset, rule, len(df), int(mask.sum()), "dropped")
    return df.loc[~mask].copy()


# --------------------------------------------------------------------------- stations
_CITY_ALIASES = {"new delhi": "Delhi", "delhi": "Delhi", "greater noida": "Greater Noida"}


def parse_station_name(name: str, cities: list[str]) -> dict:
    """Split an OpenAQ/CPCB station name such as 'Sector - 125, Noida, UP - UPPCB'.

    Returns base (site name, normalised), agency, and city. The city is searched for in the
    text after the first comma; 'Greater Noida' is checked before 'Noida' so the two are not
    confused. Unknown cities are returned as the raw locality text.
    """
    name = name.strip()
    if " - " in name:
        rest, agency = name.rsplit(" - ", 1)
    else:
        rest, agency = name, ""
    parts = rest.split(",", 1)
    site = parts[0]
    locality = parts[1] if len(parts) > 1 else ""
    loc_l = locality.lower()
    city = None
    if "greater noida" in loc_l:
        city = "Greater Noida"
    else:
        for c in cities:
            if c.lower() in loc_l:
                city = c
                break
    if city is None:
        loc_clean = locality.split(",")[0].strip()
        city = _CITY_ALIASES.get(loc_clean.lower(), loc_clean or "Unknown")
    base = re.sub(r"[^a-z0-9]", "", site.lower())
    agency = re.sub(r"[^A-Za-z]", "", agency).upper()
    return {"base": base, "agency": agency, "city": city, "site": site.strip()}


def station_key(name: str, cities: list[str]) -> str:
    p = parse_station_name(name, cities)
    return f"{p['city']}|{p['base']}|{p['agency']}"


# --------------------------------------------------------------------------- PM2.5
def flag_flatlines(df: pd.DataFrame, min_run: int, key: str = "station_key",
                   time_col: str = "hour_start", value_col: str = "pm25") -> pd.Series:
    """True for rows inside a run of >= min_run identical values in consecutive hours.

    A run is broken by a change in value or by a gap of more than one hour.
    """
    d = df[[key, time_col, value_col]].copy()
    d["_pos"] = np.arange(len(d))
    d = d.sort_values([key, time_col])
    new_run = (
        (d[key] != d[key].shift())
        | (d[value_col] != d[value_col].shift())
        | ((d[time_col] - d[time_col].shift()) != pd.Timedelta(hours=1))
    )
    run_id = new_run.cumsum()
    run_len = run_id.map(run_id.value_counts())
    flag = pd.Series(run_len.values >= min_run, index=d["_pos"].values)
    return flag.sort_index().set_axis(df.index)


def clean_hourly_pm25(raw: pd.DataFrame, loc_to_key: dict[int, str], cfg: dict,
                      log: CleaningLog) -> pd.DataFrame:
    """raw columns: location_id, sensors_id, datetime (str with offset), parameter, units, value."""
    c = cfg["cleaning"]
    ds = "pm25_hourly"
    df = raw.copy()
    log.add(ds, "raw PM2.5 rows read from archive", len(df), 0, "input")

    df = _drop(df, df["units"] != UGM3, log, ds, f"unit is not {UGM3}")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = _drop(df, df["value"].isna(), log, ds, "missing / non-numeric value")
    df = _drop(df, df["value"] <= c["min_valid_ugm3"], log, ds,
               f"impossible value <= {c['min_valid_ugm3']} µg/m³ (zero/negative)")
    df = _drop(df, df["value"] > c["max_valid_ugm3"], log, ds,
               f"impossible value > {c['max_valid_ugm3']} µg/m³ (above instrument range)")

    ts = pd.to_datetime(df["datetime"], errors="coerce", utc=True)
    df = df.assign(ts_utc=ts)
    df = _drop(df, df["ts_utc"].isna(), log, ds, "unparseable timestamp")
    # OpenAQ timestamps mark the END of the hourly averaging period (files start at 01:00),
    # so subtract one hour to get the period start, then take the IST calendar date.
    df["hour_start"] = (df["ts_utc"] - pd.Timedelta(hours=1)).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)

    dup = df.duplicated(["location_id", "sensors_id", "datetime"], keep="first")
    df = _drop(df, dup, log, ds, "exact duplicate record (same location, sensor, timestamp)")

    df["station_key"] = df["location_id"].map(loc_to_key)
    df = _drop(df, df["station_key"].isna(), log, ds, "location not in station list")

    # The same physical station can appear under several OpenAQ location ids (feed
    # migrations). Collapse to one value per station-hour by averaging.
    n_before = len(df)
    g = df.groupby(["station_key", "hour_start"], as_index=False).agg(
        pm25=("value", "mean"), n_sources=("value", "size"),
        spread=("value", lambda s: s.max() - s.min()),
    )
    n_dup_rows = n_before - len(g)
    log.add(ds, "duplicate station-hour across location ids / sensors", n_before, n_dup_rows,
            f"merged by mean ({int((g['spread'] > 1).sum())} station-hours differed by >1 µg/m³)")
    g = g.drop(columns="spread")

    flat = flag_flatlines(g, c["flatline_hours"])
    g = _drop(g, flat, log, ds,
              f"stuck sensor: >= {c['flatline_hours']} consecutive identical hourly values")
    g["date"] = g["hour_start"].dt.date
    log.add(ds, "clean station-hours", len(g), 0, "output")
    return g.reset_index(drop=True)


# --------------------------------------------------------------------------- fires
def in_bbox(lat: pd.Series, lon: pd.Series, bbox: list[float]) -> pd.Series:
    w, s, e, n = bbox
    return (lon >= w) & (lon <= e) & (lat >= s) & (lat <= n)


def clean_fires(raw: pd.DataFrame, cfg: dict, log: CleaningLog) -> pd.DataFrame:
    f = cfg["fires"]
    ds = "fires"
    df = raw.copy()
    log.add(ds, "raw VIIRS detections read", len(df), 0, "input")
    df = _drop(df, df.duplicated(["latitude", "longitude", "acq_date", "acq_time"]), log, ds,
               "duplicate detection (same location and overpass time)")
    df = _drop(df, df["latitude"].isna() | df["longitude"].isna(), log, ds, "missing coordinates")
    df = _drop(df, ~in_bbox(df["latitude"], df["longitude"], f["bbox"]), log, ds,
               "outside Punjab+Haryana box")
    df = _drop(df, in_bbox(df["latitude"], df["longitude"], f["exclude_bbox"]), log, ds,
               "inside NCR box (local, not upwind)")
    if "type" in df.columns:
        df = _drop(df, df["type"].fillna(0).astype(int) != 0, log, ds,
                   "not a presumed vegetation fire (type != 0: static industrial/other source)")
    df = _drop(df, ~df["confidence"].isin(["l", "n", "h"]), log, ds, "unknown confidence code")
    # acq_date/acq_time are UTC (HHMM). Convert to IST so fire days align with PM2.5 days.
    hhmm = df["acq_time"].astype(int).astype(str).str.zfill(4)
    ts = pd.to_datetime(df["acq_date"] + " " + hhmm, format="%Y-%m-%d %H%M", utc=True)
    df["acq_utc"] = ts.dt.tz_localize(None)
    df["date"] = ts.dt.tz_convert("Asia/Kolkata").dt.date
    df["frp"] = pd.to_numeric(df["frp"], errors="coerce")
    n_badfrp = int((df["frp"].isna() | (df["frp"] < 0)).sum())
    log.add(ds, "FRP missing or negative", len(df), n_badfrp,
            "kept for counts; FRP set to NULL (excluded from FRP sums only)")
    df.loc[df["frp"] < 0, "frp"] = np.nan
    df["in_core_box"] = in_bbox(df["latitude"], df["longitude"], f["core_bbox"])
    for code, label in (("l", "low"), ("n", "nominal"), ("h", "high")):
        log.add(ds, f"confidence = {label}", len(df), int((df["confidence"] == code).sum()),
                "kept in table; filter applied at aggregation" + (" (excluded by default)" if code not in f["default_confidence"] else ""))
    out = df.rename(columns={"latitude": "lat", "longitude": "lon"})[
        ["lat", "lon", "acq_utc", "date", "confidence", "frp", "daynight", "in_core_box"]
    ]
    log.add(ds, "clean detections", len(out), 0, "output")
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------- weather
_WEATHER_RANGES = {
    "temperature_2m": (-20, 55), "relative_humidity_2m": (0, 100),
    "wind_speed_10m": (0, 60), "wind_speed_100m": (0, 80),
    "wind_direction_10m": (0, 360), "wind_direction_100m": (0, 360),
    "boundary_layer_height": (0, 6000),
}


def clean_weather(raw: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    ds = "weather_hourly"
    df = raw.copy()
    log.add(ds, "raw hourly weather rows", len(df), 0, "input")
    df = _drop(df, df.duplicated(["city", "time"]), log, ds, "duplicate city-hour")
    for col, (lo, hi) in _WEATHER_RANGES.items():
        bad = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
        log.add(ds, f"{col} outside [{lo}, {hi}]", len(df), int(bad.sum()), "set to NULL")
        df.loc[bad, col] = np.nan
        log.add(ds, f"{col} missing", len(df), int(df[col].isna().sum()), "left NULL (excluded from daily mean)")
    log.add(ds, "clean hourly weather rows", len(df), 0, "output")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- wind helpers
def in_sector(deg, lo: float, hi: float):
    """True if wind direction (degrees FROM, 0-360) lies clockwise from lo to hi (wraps 360)."""
    deg = np.mod(np.asarray(deg, dtype=float), 360)
    out = (deg >= lo) & (deg < hi) if lo <= hi else (deg >= lo) | (deg < hi)
    return np.where(np.isnan(deg), False, out)


def vector_mean_direction(speed, direction_deg) -> float:
    """Speed-weighted mean wind direction (degrees FROM), via u/v components."""
    s = np.asarray(speed, float)
    d = np.radians(np.asarray(direction_deg, float))
    u = np.nanmean(-s * np.sin(d))
    v = np.nanmean(-s * np.cos(d))
    return float(np.mod(np.degrees(np.arctan2(-u, -v)), 360))
