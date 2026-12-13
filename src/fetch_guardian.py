"""Stage 2: Guardian Open Platform. One verbatim raw file per request:
data/raw/guardian/{agent}/{quarter}_p{page}.json. Existing files are never re-fetched, so the stage is resumable."""
from __future__ import annotations

import argparse
import os
import time

import requests

from common import (RAW, atomic_write_json, get_logger, load_config, load_env, now_iso, quarter_bounds, redact,
                    register_manifest, rel, setup_logging, sha256_file, study_quarters)

URL = "https://content.guardianapis.com/search"


def reconcile_manifest() -> int:
    """Register any raw file missing from data/manifest.json (e.g. after a crash between write and register)."""
    from common import MANIFEST, read_json
    have = {e["file"] for e in read_json(MANIFEST)["files"]} if MANIFEST.exists() else set()
    n = 0
    for p in sorted((RAW / "guardian").glob("*/*.json")):
        if rel(p) in have:
            continue
        d = read_json(p)
        resp = d["response"]
        req = d.get("_request", {})
        register_manifest({"file": rel(p), "source": "guardian", "agent": p.parent.name,
                           "params": req.get("params"), "fetched_at": req.get("fetched_at"),
                           "sha256": sha256_file(p), "n_results": len(resp.get("results", [])),
                           "total_available": resp.get("total"), "pages_available": resp.get("pages")})
        n += 1
    return n


def fetch_guardian(quarters: list[str], refresh: bool = False) -> dict:
    log = get_logger()
    cfg = load_config()["guardian"]
    key = os.environ.get("GUARDIAN_API_KEY")
    if not key:
        raise SystemExit("GUARDIAN_API_KEY missing (put it in .env; see .env.example)")
    stats = {"fetched": 0, "skipped": 0}
    for agent, query in cfg["queries"].items():
        for q in quarters:
            start, end = quarter_bounds(q)
            for page in range(1, cfg["max_pages"] + 1):
                path = RAW / "guardian" / agent / f"{q}_p{page}.json"
                if path.exists() and not refresh:
                    stats["skipped"] += 1
                    # if page 1 already shows there is no page 2, stop looking
                    from common import read_json
                    pages = read_json(path).get("response", {}).get("pages", 1)
                    if page >= pages:
                        break
                    continue
                params = {"q": query, "from-date": start.isoformat(), "to-date": end.isoformat(),
                          "show-fields": cfg["show_fields"], "order-by": cfg["order_by"],
                          "page-size": cfg["page_size"], "page": page}
                if cfg.get("api_section_filter"):
                    params["section"] = "|".join(cfg["sections"])
                data = None
                for attempt in range(1, 6):
                    r = requests.get(URL, params={**params, "api-key": key}, timeout=60)
                    if r.status_code == 429:
                        log.warning("429 rate limit (%s %s p%d); waiting %ss", agent, q, page,
                                    cfg["rate_limit_wait_seconds"])
                        time.sleep(cfg["rate_limit_wait_seconds"])
                        continue
                    if r.status_code >= 500:
                        time.sleep(10 * attempt)
                        continue
                    r.raise_for_status()
                    data = r.json()
                    break
                if data is None:
                    raise RuntimeError(f"Guardian request failed repeatedly: {agent} {q} p{page}")
                data["_request"] = {"url": redact(r.url), "params": params, "fetched_at": now_iso()}
                atomic_write_json(path, data)
                resp = data["response"]
                register_manifest({
                    "file": rel(path), "source": "guardian", "agent": agent, "params": params,
                    "fetched_at": data["_request"]["fetched_at"], "sha256": sha256_file(path),
                    "n_results": len(resp.get("results", [])), "total_available": resp.get("total"),
                    "pages_available": resp.get("pages")})
                log.info("guardian %s %s p%d: %d results (total %s)", agent, q, page,
                         len(resp.get("results", [])), resp.get("total"))
                stats["fetched"] += 1
                time.sleep(cfg["sleep_seconds"])
                if page >= resp.get("pages", 1):
                    break
    stats["manifest_reconciled"] = reconcile_manifest()
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quarters", default=None)
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args(argv)
    load_env()
    setup_logging(None)
    print(fetch_guardian(study_quarters(a.quarters), a.refresh))


if __name__ == "__main__":
    main()
