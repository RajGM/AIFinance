"""Stage 1: FRED data. Verbatim raw snapshot -> data/raw/fred/{series}.json; quarterly.csv built from raw only.

If FRED_API_KEY is set the official API (series/observations) is used. Otherwise the keyless public CSV export of the
same series (fredgraph.csv) is used and converted to the same JSON layout. Which route was used is recorded in the
manifest. If the file exists it is never re-fetched (unless --refresh)."""
from __future__ import annotations

import argparse
import csv
import io
import os

import numpy as np
import pandas as pd
import requests

from common import (PROCESSED, RAW, atomic_write_json, load_config, load_env, now_iso, quarter_bounds,
                    read_json, redact, register_manifest, rel, setup_logging, sha256_file, study_quarters,
                    next_quarter, get_logger)

API = "https://api.stlouisfed.org/fred/series/observations"
CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def _fetch_one(series: str, start: str, key: str | None) -> tuple[dict, str]:
    if key:
        params = {"series_id": series, "api_key": key, "file_type": "json", "observation_start": start}
        r = requests.get(API, params=params, timeout=60)
        r.raise_for_status()
        payload = r.json()
        payload["_route"] = "fred_api"
        return payload, redact(r.url)
    r = requests.get(CSV, params={"id": series, "cosd": start}, timeout=60)
    r.raise_for_status()
    rows = list(csv.reader(io.StringIO(r.text)))
    hdr, body = rows[0], rows[1:]
    obs = [{"date": d, "value": v if v not in ("", ".") else "."} for d, v in body]
    payload = {"series_id": series, "observation_start": start, "observations": obs, "_route": "fredgraph_csv"}
    return payload, r.url


def fetch_fred(refresh: bool = False) -> dict:
    log = get_logger()
    cfg = load_config()
    key = os.environ.get("FRED_API_KEY") or None
    start = str(cfg["period"]["fetch_start"])
    done = skipped = 0
    for s in cfg["fred_series"]:
        path = RAW / "fred" / f"{s}.json"
        if path.exists() and not refresh:
            log.info("fetch_fred SKIP %s (snapshot exists)", s)
            skipped += 1
            continue
        payload, url = _fetch_one(s, start, key)
        payload["_fetched_at"] = now_iso()
        atomic_write_json(path, payload)
        obs = payload["observations"]
        register_manifest({
            "file": rel(path), "source": "fred", "series": s, "route": payload["_route"], "url": url,
            "params": {"series_id": s, "observation_start": start}, "fetched_at": payload["_fetched_at"],
            "sha256": sha256_file(path), "n_results": len(obs),
            "first_obs": obs[0]["date"], "last_obs": obs[-1]["date"]})
        log.info("fetch_fred %s: %d obs (%s .. %s) via %s", s, len(obs), obs[0]["date"], obs[-1]["date"],
                 payload["_route"])
        done += 1
    return {"fetched": done, "skipped": skipped}


def _series(name: str) -> pd.Series:
    raw = read_json(RAW / "fred" / f"{name}.json")
    df = pd.DataFrame(raw["observations"])
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"].replace(".", np.nan), errors="coerce")
    return df.set_index("date")["value"].sort_index()


def build_quarterly() -> pd.DataFrame:
    """quarterly.csv from the raw FRED files only (deterministic)."""
    cpi_m = _series("CPIAUCSL").asfreq("MS")
    un_m = _series("UNRATE").asfreq("MS")
    be_d = _series("T10YIE")

    # Monthly YoY (used only as "last three monthly readings" input); needs a complete monthly index.
    yoy_m = 100 * (cpi_m / cpi_m.shift(12) - 1)

    q = pd.DataFrame({
        "cpi_avg": cpi_m.resample("QS").mean(),
        "cpi_n_months": cpi_m.resample("QS").count(),
        "unrate_avg": un_m.resample("QS").mean(),
        "unrate_n_months": un_m.resample("QS").count(),
        "t10yie_avg": be_d.resample("QS").mean(),
    })
    q["pi_yoy"] = 100 * (q["cpi_avg"] / q["cpi_avg"].shift(4) - 1)
    q["pi_prev"] = q["pi_yoy"].shift(1)
    q["d_pi"] = q["pi_yoy"] - q["pi_prev"]
    q["pi_next"] = q["pi_yoy"].shift(-1)
    q["target_up"] = np.where(q["pi_next"].notna(), (q["pi_next"] > q["pi_yoy"]).astype(float), np.nan)
    q["d_unrate"] = q["unrate_avg"] - q["unrate_avg"].shift(1)
    # QoQ annualised (robustness only)
    q["pi_qoq_ann"] = 400 * np.log(q["cpi_avg"] / q["cpi_avg"].shift(1))
    q["pi_qoq_ann_next"] = q["pi_qoq_ann"].shift(-1)
    q["target_up_qoq"] = np.where(q["pi_qoq_ann_next"].notna(), (q["pi_qoq_ann_next"] > q["pi_qoq_ann"]).astype(float), np.nan)
    for i in range(3):
        vals = []
        for qs in q.index:
            m = qs + pd.DateOffset(months=i)
            vals.append(yoy_m.get(m, np.nan))
        q[f"yoy_m{i + 1}"] = vals
    q["be_next"] = q["t10yie_avg"].shift(-1)
    q["d_be_next_bp"] = 100 * (q["be_next"] - q["t10yie_avg"])
    q.index = [f"{d.year}Q{(d.month - 1) // 3 + 1}" for d in q.index]
    q.index.name = "quarter"
    # keep only complete quarters (3 CPI months) except when a month is genuinely missing in FRED
    cols = ["cpi_avg", "pi_yoy", "pi_next", "target_up", "unrate_avg", "d_unrate", "pi_prev", "d_pi",
            "yoy_m1", "yoy_m2", "yoy_m3", "t10yie_avg", "be_next", "d_be_next_bp", "pi_qoq_ann", "pi_qoq_ann_next",
            "target_up_qoq", "cpi_n_months", "unrate_n_months"]
    out = q[cols].round(4)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    out.to_csv(PROCESSED / "quarterly.csv", lineterminator="\n")
    return out


def check_target_rows() -> None:
    """Guide 3.3: every study quarter must have a scorable target (needs the following quarter's CPI)."""
    q = pd.read_csv(PROCESSED / "quarterly.csv", index_col=0)
    missing = [x for x in study_quarters() if pd.isna(q.loc[x, "target_up"])]
    if missing:
        raise SystemExit(f"Target missing for {missing}: need CPI for {next_quarter(study_quarters()[-1])}")
    short = q[(q["cpi_n_months"] < 3) & (q.index >= "2022Q4")]
    for idx in short.index:
        get_logger().warning("quarter %s has only %d CPI months in FRED (averaged over available months)",
                             idx, short.loc[idx, "cpi_n_months"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--run-id", default=None)
    a = ap.parse_args(argv)
    load_env()
    setup_logging(None)
    fetch_fred(a.refresh)
    q = build_quarterly()
    check_target_rows()
    print(q.loc["2022Q4":"2026Q3", ["cpi_avg", "pi_yoy", "d_pi", "target_up", "unrate_avg", "d_unrate", "cpi_n_months"]])


if __name__ == "__main__":
    main()
