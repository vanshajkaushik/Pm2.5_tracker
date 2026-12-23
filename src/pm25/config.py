"""Config loading and project paths (all relative to the repo root)."""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
DB_PATH = PROCESSED / "pm25.duckdb"
SQL_DIR = ROOT / "sql"
FIG_DIR = ROOT / "reports" / "figures"
TABLE_DIR = ROOT / "reports" / "tables"

load_dotenv(ROOT / ".env")


def load_config() -> dict:
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def season_bounds(cfg: dict, year: int) -> tuple[date, date]:
    p = cfg["period"]
    s = date.fromisoformat(f"{year}-{p['start_mmdd']}")
    e = date.fromisoformat(f"{year}-{p['end_mmdd']}")
    return s, e


def require_env(name: str) -> str:
    val = os.environ.get(name)
    if not val:
        raise SystemExit(
            f"Missing environment variable {name}. Put `{name}=...` in .env at the repo root."
        )
    return val


for d in (RAW, INTERIM, PROCESSED, FIG_DIR, TABLE_DIR):
    try:
        d.mkdir(parents=True, exist_ok=True)
    except OSError:  # read-only host (e.g. a hosted dashboard): folders are only needed by the pipeline
        pass
