"""Render README.md, REPORT.md and DATA_SOURCES.md from templates/ + reports/results.json.

No result is typed by hand: templates hold ${placeholders} only, and every placeholder is
filled from results.json (or raw-file metadata for access dates). Rendering fails loudly
if any placeholder is missing, so a document can never ship with a stale or empty number.
Wording that depends on a result (e.g. "significantly larger") is also chosen here by code.
"""
from __future__ import annotations

import json
import string
from datetime import datetime, timezone

import pandas as pd

from .config import RAW, ROOT, TABLE_DIR, load_config


def flatten(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flatten(v, f"{prefix}{k}_".replace(" ", "_").replace("/", "")))
    elif isinstance(d, list) and not any(isinstance(x, (dict, list)) for x in d):
        out[prefix[:-1]] = ", ".join(map(str, d))
        for i, x in enumerate(d):
            out[f"{prefix}{i}"] = x
    else:
        out[prefix[:-1]] = d
    return out


def fmt_num(v):
    if isinstance(v, float):
        return f"{v:,.0f}" if abs(v) >= 1000 else (f"{v:g}" if v == round(v, 2) else f"{v:.2f}")
    if isinstance(v, int) and not isinstance(v, bool):
        return f"{v:,d}" if abs(v) >= 10000 else str(v)
    return str(v)


def pval(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def access_dates() -> dict:
    out = {}
    loc = json.loads((RAW / "openaq" / "locations.json").read_text())
    out["access_openaq"] = loc["accessed_utc"][:10]
    w = sorted((RAW / "weather").glob("*.json"))
    out["access_weather"] = json.loads(w[-1].read_text()).get("_accessed_utc", "")[:10]
    f = sorted((RAW / "firms").glob("*.csv"), key=lambda p: p.stat().st_mtime)
    out["access_firms"] = datetime.fromtimestamp(f[-1].stat().st_mtime, tz=timezone.utc).date().isoformat()
    oaq_files = list((RAW / "openaq" / "records").rglob("*.csv.gz"))
    out["n_openaq_files"] = f"{len(oaq_files):,d}"
    failed = (RAW / "openaq" / "failed_downloads.txt")
    out["n_openaq_failed"] = str(len([x for x in failed.read_text().splitlines() if x.strip()])) if failed.exists() else "0"
    out["n_firms_files"] = str(len(f))
    return out


def fraction_phrase(pct: float) -> str:
    anchors = [(10, "about a tenth"), (20, "about a fifth"), (25, "about a quarter"), (33, "about a third"),
               (40, "about two-fifths"), (50, "about half"), (67, "about two-thirds"), (75, "about three-quarters")]
    return min(anchors, key=lambda a: abs(a[0] - pct))[1]


def derived(res: dict, cfg: dict) -> dict:
    m = res["model"]
    lag = res["lag"]
    d = {}
    share = m["share_of_level_pct"]["est"]
    d["t1_heading"] = (f"Fires upwind are associated with {fraction_phrase(share)} of Oct-Nov PM2.5"
                       + (", not most of it" if share < 50 else ""))
    d["t1_sowhat"] = ("stubble burning is a large, measurable contributor, but most of the winter PM2.5 load comes "
                      "from other sources trapped by winter meteorology. Policy that targets only fires would leave "
                      "most of the problem in place." if m["share_of_level_pct"]["hi"] < 50 else
                      "fires are a major contributor; cutting them should visibly lower Oct-Nov PM2.5, though weather "
                      "and local sources still matter.")
    lv = lag["level"]["Wind from NW/N"]["r_by_lag"].values()
    d["level_nw_r_min"], d["level_nw_r_max"] = f"{min(lv):.2f}", f"{max(lv):.2f}"
    pk = lag["change"]["Wind from NW/N"]["peak_lag"]
    d["t2_heading"] = (f"PM2.5 follows jumps in fire activity with a lag of about {pk} day{'s' if pk != 1 else ''}"
                       + (", more strongly on north-westerly days" if m["nw_minus_other"]["lo"] > 0 else
                          "; the wind-sector difference is suggestive but not statistically clear"
                          if m["nw_minus_other"]["est"] > 0 else "; wind sector makes no clear difference"))
    sd = res["sd_effects"]
    weather_big = max(abs(sd["wind"]), abs(sd["blh"]))
    rel = ("more than" if weather_big > 1.25 * abs(sd["fires"]) else
           "less than" if weather_big < 0.8 * abs(sd["fires"]) else "about as much as")
    d["sd_rel"] = rel
    et = res["embassy_trend"]
    if et["fires_change_pct"] <= -30 and et["pm_change_pct"] > -10:
        d["t3_heading"] = (f"Fire detections fell {abs(et['fires_change_pct']):.0f}% from {et['first_year']} to "
                           f"{et['last_year']}, but Oct-Nov PM2.5 did not fall")
    elif et["fires_change_pct"] <= -30:
        d["t3_heading"] = (f"Fire detections fell {abs(et['fires_change_pct']):.0f}% from {et['first_year']} to "
                           f"{et['last_year']}, and Oct-Nov PM2.5 fell {abs(et['pm_change_pct']):.0f}%")
    else:
        d["t3_heading"] = "Year-to-year changes in fires and PM2.5 do not move in lockstep"
    d["embassy_pm_change_signed"] = f"{et['pm_change_pct']:+.0f}"
    d["embassy_fires_change_signed"] = f"{et['fires_change_pct']:+.0f}"
    pmc, fc = res["pm_core_change_pct"], res["fires_change_pm_years_pct"]
    d["yoy_years_txt"] = ", ".join(map(str, res["yoy_years"]))
    d["yoy_excluded_txt"] = (f" {', '.join(map(str, res['yoy_years_excluded']))} is left out of year-over-year comparisons "
                             f"because it has fewer than {cfg['analysis']['min_core_days_for_yoy']} Oct-Nov days of data."
                             if res["yoy_years_excluded"] else "")
    d["t3_trend"] = (f"Between {min(res['yoy_years'])} and {max(res['yoy_years'])}, Oct-Nov fire detections changed by "
                     f"{fc:+.0f}% and Delhi's Oct-Nov PM2.5 by {pmc:+.0f}%")
    diff = m["nw_minus_other"]
    if diff["lo"] > 0:
        d["nw_vs_other_phrase"] = "larger than on other-wind days, and the gap is statistically clear"
    elif diff["est"] > 0:
        d["nw_vs_other_phrase"] = ("larger than on other-wind days, but the gap is not statistically "
                                   "distinguishable from zero")
    else:
        d["nw_vs_other_phrase"] = "not larger than on other-wind days"
    d["nw_minus_other_p"] = pval(diff["p"])
    d["cum_nw_p"] = pval(m["cum_nw"]["p"])
    d["cum_other_p"] = pval(m["cum_other"]["p"])
    for k in ("ws10_ms", "blh_100m", "diwali", "temp_c", "rh_pct"):
        d[f"coef_{k}_p"] = pval(m[f"coef_{k}"]["p"])
    chg = lag["change"]["Wind from NW/N"]
    sig = [k for k, v in chg["ci_excludes_zero"].items() if v and chg["r_by_lag"][k] > 0]
    d["change_nw_sig_pos_lags"] = ", ".join(map(str, sig)) if sig else "none"
    cho = lag["change"]["Other wind"]
    sig_o = [k for k, v in cho["ci_excludes_zero"].items() if v and cho["r_by_lag"][k] > 0]
    d["change_other_sig_pos_lags"] = ", ".join(map(str, sig_o)) if sig_o else "none"
    rob = res["robustness"]
    d["rob_holds_phrase"] = ("holds in every specification" if rob["n_nw_ci_above_zero"] == rob["n_specs"]
                             else f"holds in {rob['n_nw_ci_above_zero']} of {rob['n_specs']} specifications")
    d["rob_failed"] = ", ".join(rob["failed_specs"]) if rob["failed_specs"] else "none"
    d["rob_not_sig"] = ", ".join(rob["specs_nw_ci_not_above_zero"]) if rob["specs_nw_ci_not_above_zero"] else "none"
    yrs = res["pm_years_main"]
    d["pm_years_range"] = f"{min(yrs)}-{max(yrs)}"
    f = res["fires_core_by_year"]
    fy = sorted(f, key=int)
    d["fires_first_year"], d["fires_last_year"] = fy[0], fy[-1]
    d["fires_first"] = f"{f[fy[0]]:,d}"
    d["fires_last"] = f"{f[fy[-1]]:,d}"
    d["fires_change_pct"] = f"{100 * (f[fy[-1]] / f[fy[0]] - 1):+.0f}"
    peak_y = max(fy, key=lambda y: f[y])
    d["fires_peak_year"], d["fires_peak"] = peak_y, f"{f[peak_y]:,d}"
    sm = res["season_main"]
    d["season_table"] = "\n".join(
        f"| {y} | {v['baseline']} | {v['core']}{'' if v['adequate'] else ' (low coverage)'} | {v['peak7']} "
        f"| {v['days_core']} | {v['fires_core']:,d} |"
        for y, v in sorted(sm.items(), key=lambda kv: int(kv[0])))
    rob_df = pd.read_csv(TABLE_DIR / "robustness.csv")
    rob_df = rob_df[rob_df["ok"]]
    d["robustness_table"] = "\n".join(
        f"| {r.group} | {r.spec} | {r.years} | {r.n} | {r.cum_nw:.2f} [{r.cum_nw_lo:.2f}, {r.cum_nw_hi:.2f}] "
        f"| {r.cum_other:.2f} [{r.cum_other_lo:.2f}, {r.cum_other_hi:.2f}] | {100 * r.share_level:.0f}% |"
        for r in rob_df.itertuples())
    ms = cfg["cleaning"]["min_stations_per_city_day"]
    d["min_stations_txt"] = "; ".join(f"{k} \u2265 {v}" for k, v in ms.items() if k != "default") + \
        f"; other cities \u2265 {ms['default']}"
    d["pm_years_missing_txt"] = " and ".join(map(str, res["pm_years_missing"])) or "none"
    lo, hi = cfg["analysis"]["nw_sector_deg"]
    d["nw_sector_txt"] = f"{lo}\u00b0 to {hi}\u00b0, clockwise through north"
    d["share_phrase"] = fraction_phrase(m["share_of_level_pct"]["est"])
    ue = res["us_embassy"]["share_level_pct"]
    base = m["share_of_level_pct"]
    d["embassy_vs_base_phrase"] = ("inside the CPCB baseline's confidence interval" if base["lo"] <= ue <= base["hi"]
                                   else "outside the CPCB baseline's confidence interval")
    sr = res["satellite_stations_per_day_range"]
    d["sat_stations_txt"] = f"{sr[0]}-{sr[1]}"
    return d


def render(name: str, values: dict) -> None:
    tmpl = string.Template((ROOT / "templates" / f"{name}.tmpl").read_text())
    try:
        text = tmpl.substitute(values)
    except KeyError as e:
        raise SystemExit(f"[docs] {name}: no value for placeholder {e}. Not writing a document with gaps.")
    (ROOT / name).write_text(text)
    print(f"[docs] wrote {name}")


def main() -> None:
    cfg = load_config()
    res = json.loads((ROOT / "reports" / "results.json").read_text())
    vals = {k: fmt_num(v) for k, v in flatten(res).items()}
    vals.update(derived(res, cfg))
    vals.update(access_dates())
    for name in ("README.md", "REPORT.md", "DATA_SOURCES.md"):
        render(name, vals)


if __name__ == "__main__":
    main()
