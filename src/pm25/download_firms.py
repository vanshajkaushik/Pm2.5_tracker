"""Download NASA FIRMS VIIRS active-fire detections for the Punjab+Haryana box.

Needs FIRMS_MAP_KEY. One CSV is saved per request window under data/raw/firms/ and
reused on re-runs. An empty window (header only) is a valid result: no fires.
"""
from __future__ import annotations

import time
from datetime import timedelta

import requests

from .config import RAW, load_config, require_env, season_bounds

OUT = RAW / "firms"
URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{product}/{bbox}/{days}/{date}"


def main() -> None:
    cfg = load_config()
    key = require_env("FIRMS_MAP_KEY")
    f = cfg["fires"]
    bbox = ",".join(str(v) for v in f["bbox"])
    OUT.mkdir(parents=True, exist_ok=True)
    n_new = 0
    for year in cfg["period"]["years"]:
        start, end = season_bounds(cfg, year)
        d = start
        while d <= end:
            days = min(f["day_range"], (end - d).days + 1)
            dest = OUT / f"{f['product']}_{d.isoformat()}_{days}d.csv"
            if not dest.exists():
                url = URL.format(key=key, product=f["product"], bbox=bbox, days=days, date=d)
                err = ""
                for attempt in range(6):
                    try:
                        r = requests.get(url, timeout=180)
                        if r.status_code == 200 and r.text.startswith("latitude"):
                            break
                        err = f"{r.status_code} {r.text[:200]}"
                    except requests.RequestException as exc:
                        err = repr(exc)
                    time.sleep(10 * (attempt + 1))
                else:
                    raise RuntimeError(f"FIRMS request failed for {d}: {err}")
                dest.write_text(r.text)
                n_new += 1
                time.sleep(f["request_sleep_s"])
            d += timedelta(days=days)
    print(f"[firms] done ({n_new} new files)")


if __name__ == "__main__":
    main()
