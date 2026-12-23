"""Download hourly ERA5-based weather from the Open-Meteo historical archive (no key)."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import requests

from .config import RAW, load_config, season_bounds

OUT = RAW / "weather"
URL = "https://archive-api.open-meteo.com/v1/archive"


def main() -> None:
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    for city, c in cfg["cities"].items():
        for year in cfg["period"]["years"]:
            dest = OUT / f"{city}_{year}.json"
            if dest.exists():
                continue
            s, e = season_bounds(cfg, year)
            r = requests.get(
                URL,
                params={
                    "latitude": c["lat"], "longitude": c["lon"],
                    "start_date": s.isoformat(), "end_date": e.isoformat(),
                    "hourly": ",".join(cfg["weather"]["hourly_vars"]),
                    "timezone": cfg["weather"]["timezone"],
                    "wind_speed_unit": "ms",
                },
                timeout=120,
            )
            r.raise_for_status()
            payload = r.json()
            payload["_accessed_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            dest.write_text(json.dumps(payload))
    print("[weather] done")


if __name__ == "__main__":
    main()
