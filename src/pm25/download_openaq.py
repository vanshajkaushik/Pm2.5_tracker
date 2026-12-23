"""Download CPCB hourly PM2.5 for Delhi-NCR from OpenAQ.

Step 1 uses the OpenAQ v3 API (needs OPENAQ_API_KEY) only to list stations in the NCR box.
Step 2 downloads the hourly files for each station from the public OpenAQ S3 archive
(no key). Files are cached: re-running only fetches files not already on disk.
"""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import requests

from .config import RAW, load_config, require_env

OUT = RAW / "openaq"
API = "https://api.openaq.org/v3/locations"


def discover_locations(cfg: dict) -> list[dict]:
    key = require_env("OPENAQ_API_KEY")
    w, s, e, n = cfg["openaq"]["station_bbox"]
    results, page = [], 1
    while True:
        r = requests.get(
            API,
            headers={"X-API-Key": key},
            params={"bbox": f"{w},{s},{e},{n}", "parameters_id": 2, "limit": 1000, "page": page},
            timeout=60,
        )
        r.raise_for_status()
        batch = r.json()["results"]
        results += batch
        if len(batch) < 1000:
            break
        page += 1
    # supplementary locations (e.g. US Embassy) fetched explicitly by id
    have = {l["id"] for l in results}
    for lid in cfg["openaq"]["supplementary_location_ids"]:
        if lid not in have:
            r = requests.get(f"{API}/{lid}", headers={"X-API-Key": key}, timeout=60)
            r.raise_for_status()
            results += r.json()["results"]
    return results


def selected_ids(cfg: dict, locations: list[dict]) -> list[int]:
    provs = set(cfg["openaq"]["providers"])
    ids = [l["id"] for l in locations if l["provider"]["name"] in provs]
    return sorted(set(ids) | set(cfg["openaq"]["supplementary_location_ids"]))


def _list_keys(session: requests.Session, base: str, prefix: str) -> list[str]:
    keys, token = [], None
    while True:
        params = {"list-type": 2, "prefix": prefix}
        if token:
            params["continuation-token"] = token
        for attempt in range(6):
            try:
                resp = session.get(base + "/", params=params, timeout=60)
                resp.raise_for_status()
                x = resp.text
                break
            except requests.RequestException:
                time.sleep(2 ** attempt)
        else:
            raise RuntimeError(f"S3 listing failed for {prefix}")
        keys += re.findall(r"<Key>([^<]+)</Key>", x)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", x)
        if not m:
            return keys
        token = m.group(1)


def main() -> None:
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    locs = discover_locations(cfg)
    meta = {
        "accessed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": API,
        "results": locs,
    }
    (OUT / "locations.json").write_text(json.dumps(meta, indent=1))
    ids = selected_ids(cfg, locs)
    print(f"[openaq] {len(locs)} PM2.5 locations found; {len(ids)} selected for download")

    base = cfg["openaq"]["s3_bucket_url"]
    session = requests.Session()
    months = range(int(cfg["period"]["start_mmdd"][:2]), int(cfg["period"]["end_mmdd"][:2]) + 1)
    prefixes = [
        f"records/csv.gz/locationid={lid}/year={y}/month={m:02d}/"
        for lid in ids for y in cfg["period"]["years"] for m in months
    ]
    with ThreadPoolExecutor(8) as ex:
        key_lists = list(ex.map(lambda p: _list_keys(session, base, p), prefixes))
    keys = [k for ks in key_lists for k in ks]
    todo = [k for k in keys if not (OUT / k).exists()]
    print(f"[openaq] {len(keys)} daily files in archive, {len(todo)} to download")

    def fetch(k: str) -> str | None:
        dest = OUT / k
        dest.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(8):
            try:
                r = session.get(f"{base}/{k}", timeout=60)
                r.raise_for_status()
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(r.content)
                tmp.rename(dest)
                return None
            except requests.RequestException:
                time.sleep(min(2 ** attempt, 30))
        return k

    with ThreadPoolExecutor(16) as ex:
        failed = [k for k in ex.map(fetch, todo) if k]
    # Failed files are recorded, never filled in. Re-running retries them.
    (OUT / "failed_downloads.txt").write_text("\n".join(failed))
    print(f"[openaq] done; {len(failed)} files failed (listed in data/raw/openaq/failed_downloads.txt)")


if __name__ == "__main__":
    main()
