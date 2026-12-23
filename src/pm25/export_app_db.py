"""Export the small database the dashboard needs (app/data/app.duckdb).

The full database (data/processed/pm25.duckdb) holds hourly station data and is not
committed. The dashboard only needs daily tables and fire points, so this copies just
those, letting a hosted copy of the app (e.g. Streamlit Community Cloud) run from the repo.
"""
from __future__ import annotations

import duckdb

from .config import DB_PATH, ROOT

APP_DB = ROOT / "app" / "data" / "app.duckdb"
TABLES = ["calendar", "pm_series", "daily_fires", "daily_weather", "fire_lags", "fire_points"]


def main() -> None:
    APP_DB.parent.mkdir(parents=True, exist_ok=True)
    if APP_DB.exists():
        APP_DB.unlink()
    con = duckdb.connect(str(APP_DB))
    con.execute(f"ATTACH '{DB_PATH}' AS src (READ_ONLY)")
    for t in TABLES:
        con.execute(f"CREATE TABLE {t} AS SELECT * FROM src.{t}")
    con.execute("DETACH src")
    con.execute("CHECKPOINT")
    con.close()
    print(f"[app-db] wrote {APP_DB.relative_to(ROOT)} ({APP_DB.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
