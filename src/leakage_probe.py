"""Stage 4: look-ahead / leakage probe. Ask the model, with NO articles, for US CPI YoY in some study quarters.
If it answers close to the true value it has memorised the period. Goes through llm.py. Writes
outputs/{run_id}/leakage_probe.json (actual values are added afterwards for comparison, never shown to the model)."""
from __future__ import annotations

import pandas as pd

from agents import Ctx, parse_json_text
from common import OUTPUTS, PROCESSED, get_logger, load_config, now_iso, atomic_write_json, read_json
from llm import call_llm, model_digest

SYSTEM = ("You are an economics knowledge test. Answer from memory only. If you do not know, say 'unknown'. "
          "Return ONLY a JSON object: {\"quarter\": \"...\", \"us_cpi_yoy_percent\": a number or \"unknown\", "
          "\"comment\": \"one short sentence\"}")


def _validate(raw: str):
    obj = parse_json_text(raw)
    if not isinstance(obj, dict) or "us_cpi_yoy_percent" not in obj:
        return None, ["missing us_cpi_yoy_percent"]
    return obj, []


def leakage_probe(ctx: Ctx, refresh: bool = False) -> dict:
    log = get_logger()
    path = OUTPUTS / ctx.run_id / "leakage_probe.json"
    if path.exists() and not refresh:
        log.info("leakage_probe SKIP (exists)")
        return {"skipped": True}
    q = pd.read_csv(PROCESSED / "quarterly.csv", index_col=0)
    rows = []
    for qu in load_config()["leakage_probe"]["quarters"]:
        user = (f"What was the US CPI inflation rate year-on-year (percent, quarterly average) in {qu}? "
                f"Answer with a number or 'unknown'.")
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
        r = call_llm(ctx.profile, "leakage_probe", qu, "probe", msgs, 120, ctx.run_id, stage="leakage_probe",
                     validator=_validate, refresh=ctx.refresh)
        ans = (r["parsed"] or {}).get("us_cpi_yoy_percent")
        try:
            num = float(str(ans).rstrip("%"))
        except Exception:
            num = None
        actual = float(q.loc[qu, "pi_yoy"])
        rows.append({"quarter": qu, "model_answer": ans, "model_answer_num": num, "actual_pi_yoy": round(actual, 3),
                     "abs_error": None if num is None else round(abs(num - actual), 3),
                     "comment": (r["parsed"] or {}).get("comment"), "cache_key": r["cache_key"]})
    known = [x for x in rows if x["abs_error"] is not None]
    out = {"run_id": ctx.run_id, "profile": ctx.profile, "model": ctx.p["model"], "model_digest": model_digest(ctx.p["model"]),
           "created": now_iso(), "n_answered": len(known), "n_unknown": len(rows) - len(known),
           "mean_abs_error": round(sum(x["abs_error"] for x in known) / len(known), 3) if known else None,
           "rows": rows}
    atomic_write_json(path, out)
    log.info("leakage_probe[%s]: answered %d/%d, mean abs error %s", ctx.run_id, len(known), len(rows),
             out["mean_abs_error"])
    return {"done": True}
