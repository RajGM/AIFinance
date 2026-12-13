"""Stage 3: freeze the exact inputs each agent will see.

Reads only data/raw/ + data/processed/quarterly.csv. Writes
  data/processed/articles_by_quarter.jsonl
  data/processed/article_counts.csv
  data/processed/agent_inputs/{profile}/{quarter}_{agent}.json   (agent in inflation|unemployment|fundamentals)
Agents read ONLY the agent_inputs files, which is the audit trail for 'no look-ahead'."""
from __future__ import annotations

import argparse
import html
import json
import re

import numpy as np
import pandas as pd

from common import (PROCESSED, RAW, atomic_write_json, atomic_write_text, get_logger, load_config, load_env,
                    now_iso, quarter_bounds, read_json, rel, setup_logging, study_quarters, parse_quarter)

TAG = re.compile(r"<[^>]+>")


def clean(s: str | None) -> str:
    s = html.unescape(TAG.sub(" ", s or ""))
    return re.sub(r"\s+", " ", s).strip()


def us_regex(markers: list[str]) -> re.Pattern:
    return re.compile("|".join(r"(?<!\w)" + re.escape(m) + r"(?!\w)" for m in markers))  # case-sensitive on purpose


def load_raw_articles(agent: str, quarter: str) -> tuple[list[dict], dict]:
    arts, total, pages = [], None, 0
    for p in sorted((RAW / "guardian" / agent).glob(f"{quarter}_p*.json"), key=lambda x: int(x.stem.split("_p")[1])):
        d = read_json(p)
        resp = d["response"]
        total = resp.get("total", total)
        pages += 1
        for r in resp.get("results", []):
            f = r.get("fields", {}) or {}
            arts.append({"id": r["id"], "date": r["webPublicationDate"], "url": r["webUrl"],
                         "section": r.get("sectionId"), "headline": clean(f.get("headline") or r.get("webTitle")),
                         "trail": clean(f.get("trailText")), "body": clean(f.get("bodyText")),
                         "rank": len(arts) + 1})
    seen, uniq = set(), []
    for a in arts:
        if a["id"] not in seen:
            seen.add(a["id"])
            uniq.append(a)
    return uniq, {"total_available": total, "pages_fetched": pages, "n_retrieved": len(uniq)}


def apply_us_filter(arts: list[dict], cfg_g: dict):
    rx = us_regex(cfg_g["us_markers"])
    secs = set(cfg_g["sections"])
    kept, drop_section, drop_marker = [], 0, 0
    for a in arts:
        if a["section"] not in secs:
            drop_section += 1
            a["kept"] = False
            a["drop_reason"] = "section"
            continue
        if not rx.search(f"{a['headline']} {a['trail']} {a['body']}"):
            drop_marker += 1
            a["kept"] = False
            a["drop_reason"] = "no_us_marker"
            continue
        a["kept"] = True
        kept.append(a)
    return kept, {"dropped_section": drop_section, "dropped_no_us_marker": drop_marker, "n_after_filter": len(kept)}


def article_text(a: dict, body_words: int) -> str:
    parts = [a["headline"]]
    if a["trail"]:
        parts.append(a["trail"])
    t = " - ".join(parts)
    if body_words > 0 and a["body"]:
        t += " | " + " ".join(a["body"].split()[:body_words])
    return t


def build_news_inputs(profile: str, quarters: list[str]) -> list[dict]:
    cfg = load_config()
    p = cfg["profiles"][profile]
    rows = []
    for agent in cfg["guardian"]["queries"]:
        for q in quarters:
            arts, rc = load_raw_articles(agent, q)
            kept, fc = apply_us_filter(arts, cfg["guardian"])
            chosen = kept[: p["max_articles"]]
            items, lines = [], []
            for i, a in enumerate(chosen, 1):
                txt = article_text(a, p["body_words"])
                items.append({"n": i, "id": a["id"], "date": a["date"][:10], "url": a["url"], "section": a["section"],
                              "guardian_rank": a["rank"], "headline": a["headline"], "text": txt})
                lines.append(f"[{i}] ({a['date'][:10]}) {txt}")
            start, end = quarter_bounds(q)
            dates = sorted(a["date"][:10] for a in chosen)
            counts = {**rc, **fc, "n_given_to_agent": len(chosen),
                      "date_min": dates[0] if dates else None, "date_max": dates[-1] if dates else None}
            # guard: nothing after the end of the quarter
            assert all(it["date"] <= end.isoformat() for it in items), "look-ahead article found"
            out = {"profile": profile, "quarter": q, "agent": agent, "query": cfg["guardian"]["queries"][agent],
                   "window": [start.isoformat(), end.isoformat()], "built_at": now_iso(), "counts": counts,
                   "articles": items,
                   "text_block": "\n".join(lines) if lines else "(no articles retrieved for this quarter)"}
            atomic_write_json(PROCESSED / "agent_inputs" / profile / f"{q}_{agent}.json", out)
            rows.append({"profile": profile, "quarter": q, "agent": agent, **counts})
    return rows


def fred_table(q: str, row: pd.Series) -> dict:
    y, n = parse_quarter(q)
    months = [pd.Timestamp(y, 3 * (n - 1) + 1 + i, 1).strftime("%b %Y") for i in range(3)]

    def f(x, nd=2):
        return None if pd.isna(x) else round(float(x), nd)

    return {"quarter": q, "months": months, "pi_t": f(row["pi_yoy"]), "pi_t_minus_1": f(row["pi_prev"]),
            "delta_pi": f(row["d_pi"]), "monthly_yoy": [f(row["yoy_m1"]), f(row["yoy_m2"]), f(row["yoy_m3"])],
            "u_t": f(row["unrate_avg"]), "du_t": f(row["d_unrate"])}


def fred_table_text(t: dict) -> str:
    def v(x, unit="%"):
        return "not published" if x is None else f"{x:+.2f}{unit}" if unit == " pp" else f"{x:.2f}{unit}"
    mon = ", ".join(f"{m}: {v(x)}" for m, x in zip(t["months"], t["monthly_yoy"]))
    return (f"OFFICIAL US DATA (FRED) AVAILABLE AT THE END OF {t['quarter']}\n"
            f"- CPI inflation, year-on-year, quarterly average, {t['quarter']} (pi_t): {v(t['pi_t'])}\n"
            f"- Previous quarter (pi_t-1): {v(t['pi_t_minus_1'])}\n"
            f"- Change in the inflation rate this quarter (pi_t - pi_t-1): {v(t['delta_pi'], ' pp')}\n"
            f"- Last three monthly CPI year-on-year readings: {mon}\n"
            f"- Unemployment rate, quarterly average (u_t): {v(t['u_t'])}\n"
            f"- Change in unemployment rate this quarter (du_t): {v(t['du_t'], ' pp')}")


def build_fundamentals_inputs(profile: str, quarters: list[str]) -> None:
    q = pd.read_csv(PROCESSED / "quarterly.csv", index_col=0)
    for qu in quarters:
        t = fred_table(qu, q.loc[qu])
        out = {"profile": profile, "quarter": qu, "agent": "fundamentals", "built_at": now_iso(),
               "note": "Only observations dated on or before the end of the quarter. No t+1 values.",
               "table": t, "table_text": fred_table_text(t)}
        atomic_write_json(PROCESSED / "agent_inputs" / profile / f"{qu}_fundamentals.json", out)


def write_article_snapshot(quarters: list[str]) -> None:
    cfg = load_config()
    lines = []
    for agent in cfg["guardian"]["queries"]:
        for q in quarters:
            arts, _ = load_raw_articles(agent, q)
            apply_us_filter(arts, cfg["guardian"])
            for a in arts:
                lines.append(json.dumps({"id": a["id"], "quarter": q, "agent": agent, "date": a["date"][:10],
                                         "url": a["url"], "section": a["section"], "headline": a["headline"],
                                         "text": " ".join((a["trail"] + " " + a["body"]).split()[:300]),
                                         "guardian_rank": a["rank"], "kept_after_us_filter": a.get("kept", False),
                                         "drop_reason": a.get("drop_reason")}, ensure_ascii=False))
    atomic_write_text(PROCESSED / "articles_by_quarter.jsonl", "\n".join(lines) + "\n")


def build_inputs(profile: str, quarters: list[str], refresh: bool = False) -> dict:
    log = get_logger()
    all_q = study_quarters()
    rows = build_news_inputs(profile, quarters)
    build_fundamentals_inputs(profile, quarters)
    write_article_snapshot(all_q)
    df = pd.DataFrame(rows)
    old = PROCESSED / "article_counts.csv"
    if old.exists():
        prev = pd.read_csv(old)
        prev = prev[prev["profile"] != profile]
        df = pd.concat([prev, df], ignore_index=True)
    df["n_kept"] = df["n_after_filter"]   # kept after the US filter (before the per-profile cap)
    df.sort_values(["profile", "agent", "quarter"]).to_csv(old, index=False, lineterminator="\n")
    cur = pd.DataFrame(rows)
    for agent, g in cur.groupby("agent"):
        log.info("build_inputs[%s] %s: retrieved %d, after US filter %d, given to agent %d (min per quarter %d)",
                 profile, agent, g.n_retrieved.sum(), g.n_after_filter.sum(), g.n_given_to_agent.sum(),
                 g.n_given_to_agent.min())
    return {"quarters": len(quarters)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="main")
    ap.add_argument("--quarters", default=None)
    a = ap.parse_args(argv)
    load_env()
    setup_logging(None)
    print(build_inputs(a.profile, study_quarters(a.quarters)))


if __name__ == "__main__":
    main()
