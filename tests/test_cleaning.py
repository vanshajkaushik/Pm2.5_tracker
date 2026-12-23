import numpy as np
import pandas as pd
import pytest

from src.pm25.cleaning import (CleaningLog, clean_fires, clean_hourly_pm25, flag_flatlines,
                               in_sector, parse_station_name, station_key,
                               vector_mean_direction)

CITIES = ["Delhi", "Gurugram", "Noida", "Faridabad", "Ghaziabad"]
CFG = {
    "cleaning": {"min_valid_ugm3": 0.0, "max_valid_ugm3": 1000.0, "flatline_hours": 4},
    "fires": {"bbox": [73.8, 27.6, 77.6, 32.6], "exclude_bbox": [76.8, 28.2, 77.6, 28.95],
              "core_bbox": [73.8, 29.5, 76.95, 32.6], "default_confidence": ["n", "h"]},
}


@pytest.mark.parametrize("name,city,base,agency", [
    ("Sector - 125, Noida, UP - UPPCB", "Noida", "sector125", "UPPCB"),
    ("Knowledge Park - III, Greater Noida - UPPCB", "Greater Noida", "knowledgeparkiii", "UPPCB"),
    ("IHBAS, Dilshad Garden,New Delhi - CPCB", "Delhi", "ihbas", "CPCB"),
    ("Sector16A, Faridabad - HSPCB", "Faridabad", "sector16a", "HSPCB"),
    ("Dwarka-Sector 8, Delhi - DPCC ", "Delhi", "dwarkasector8", "DPCC"),
    ("Arya Nagar, Bahadurgarh - HSPCB", "Bahadurgarh", "aryanagar", "HSPCB"),
])
def test_parse_station_name(name, city, base, agency):
    p = parse_station_name(name, CITIES)
    assert (p["city"], p["base"], p["agency"]) == (city, base, agency)


def test_duplicate_location_ids_share_station_key():
    a = station_key("Sector16A, Faridabad - HSPCB", CITIES)
    b = station_key("Sector- 16A, Faridabad - HSPCB", CITIES)
    assert a == b
    # same site, different agency = different physical station
    assert station_key("Pusa, Delhi - IMD", CITIES) != station_key("Pusa, Delhi - DPCC", CITIES)


def _raw(rows):
    return pd.DataFrame(rows, columns=["location_id", "sensors_id", "datetime", "parameter", "units", "value"])


def test_clean_hourly_rules_and_log():
    rows = [
        (1, 10, "2020-10-01T01:00:00+05:30", "pm25", "µg/m³", "50"),
        (1, 10, "2020-10-01T01:00:00+05:30", "pm25", "µg/m³", "50"),    # exact duplicate
        (1, 10, "2020-10-01T02:00:00+05:30", "pm25", "µg/m³", "-3"),    # negative
        (1, 10, "2020-10-01T03:00:00+05:30", "pm25", "µg/m³", "1500"),  # above range
        (1, 10, "2020-10-01T04:00:00+05:30", "pm25", "µg/m³", None),    # missing
        (1, 10, "2020-10-01T05:00:00+05:30", "pm25", "ppm", "40"),      # wrong unit
        (2, 20, "2020-10-01T01:00:00+05:30", "pm25", "µg/m³", "70"),    # dup station via 2nd id
        (9, 90, "2020-10-01T01:00:00+05:30", "pm25", "µg/m³", "70"),    # unknown location
    ]
    log = CleaningLog()
    out = clean_hourly_pm25(_raw(rows), {1: "Delhi|a|X", 2: "Delhi|a|X"}, CFG, log)
    assert len(out) == 1
    assert out["pm25"].iloc[0] == 60.0          # mean of 50 and 70
    assert out["n_sources"].iloc[0] == 2
    # 01:00 marks end of the 00:00-01:00 hour, so period start is 00:00 on the same day
    assert out["hour_start"].iloc[0] == pd.Timestamp("2020-10-01 00:00")
    lg = log.to_frame().set_index("rule")["rows_affected"]
    assert lg.filter(like="zero/negative").iloc[0] == 1
    assert lg.filter(like="above instrument").iloc[0] == 1
    assert lg.filter(like="missing").iloc[0] == 1
    assert lg.filter(like="unit").iloc[0] == 1
    assert lg.filter(like="exact duplicate").iloc[0] == 1
    assert lg.filter(like="not in station list").iloc[0] == 1


def test_midnight_reading_belongs_to_previous_day():
    rows = [(1, 10, "2020-10-02T00:00:00+05:30", "pm25", "µg/m³", "80")]
    out = clean_hourly_pm25(_raw(rows), {1: "k"}, CFG, CleaningLog())
    assert str(out["date"].iloc[0]) == "2020-10-01"


def test_flatline_detection():
    t = pd.date_range("2020-10-01", periods=8, freq="h")
    df = pd.DataFrame({"station_key": "s", "hour_start": t,
                       "pm25": [10, 99, 99, 99, 99, 20, 30, 30]})
    flag = flag_flatlines(df, min_run=4)
    assert flag.tolist() == [False, True, True, True, True, False, False, False]


def test_flatline_broken_by_time_gap():
    t = pd.to_datetime(["2020-10-01 00:00", "2020-10-01 01:00", "2020-10-01 05:00", "2020-10-01 06:00"])
    df = pd.DataFrame({"station_key": "s", "hour_start": t, "pm25": [5, 5, 5, 5]})
    assert not flag_flatlines(df, min_run=4).any()


def test_clean_fires_filters_and_ist_date():
    raw = pd.DataFrame({
        "latitude":  [30.0, 30.0, 28.6, 35.0, 30.5, 30.1],
        "longitude": [75.0, 75.0, 77.2, 75.0, 75.5, 75.1],
        "acq_date": ["2020-10-31"] * 6,
        "acq_time": [2000, 2000, 800, 800, 800, 800],     # UTC HHMM
        "confidence": ["n", "n", "h", "h", "l", "h"],
        "frp": [5.0, 5.0, 3.0, 2.0, -1.0, 4.0],
        "daynight": ["N", "N", "D", "D", "D", "D"],
        "type": [0, 0, 0, 0, 0, 2],
    })
    log = CleaningLog()
    out = clean_fires(raw, CFG, log)
    assert len(out) == 2                                  # dup, NCR, outside box, type 2 removed
    # 20:00 UTC on Oct 31 is 01:30 IST on Nov 1
    assert str(out.loc[out["daynight"] == "N", "date"].iloc[0]) == "2020-11-01"
    assert out["frp"].isna().sum() == 1                   # negative FRP -> NULL, row kept


def test_in_sector_wraps_through_north():
    got = in_sector([300, 350, 0, 10, 22.5, 90, 200, np.nan], 292.5, 22.5)
    assert got.tolist() == [True, True, True, True, False, False, False, False]
    assert in_sector([100, 200], 90, 180).tolist() == [True, False]


def test_vector_mean_direction():
    assert vector_mean_direction([1, 1], [350, 10]) == pytest.approx(0, abs=1e-6) or \
        vector_mean_direction([1, 1], [350, 10]) == pytest.approx(360, abs=1e-6)
    assert vector_mean_direction([1, 1], [80, 100]) == pytest.approx(90)
    # stronger wind dominates
    assert vector_mean_direction([3, 1], [270, 0]) < 300
