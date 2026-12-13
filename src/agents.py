"""The three agents (plus the one-round debate): role prompt + input builder + JSON schema + LLM call via llm.py.

AlphaAgents-style mapping (Week 3):  Sentiment agents (inflation, unemployment)  ->  Economic Fundamentals agent
(= the 'Valuation' agent that issues the decision and allocation). Every LLM call goes through llm.call_llm()."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from common import (OUTPUTS, PROCESSED, PROMPTS, append_jsonl, atomic_write_json, atomic_write_text, get_logger,
                    load_config, now_iso, quarter_bounds, read_json, rel, sha256_text, LOGS)
from llm import LLMGenerationError, call_llm, model_digest


class AgentFailure(RuntimeError):
    def __init__(self, msg, raw=None, errors=None):
        super().__init__(msg)
        self.raw, self.errors = raw, errors or []


@dataclass
class Ctx:
    profile: str
    run_id: str
    refresh: bool = False
    dry_run: bool = False

    @property
    def p(self) -> dict:
        return load_config()["profiles"][self.profile]


# ------------------------------------------------------------------ prompts
def load_prompt(base: str, quarter: str, ctx: Ctx) -> tuple[str, str, str]:
    """base e.g. 'inflation'. Uses prompts/{base}_v1[_short].txt. Returns (text, relative path, sha256)."""
    version = load_config()["prompts"]["version"]
    variant = ctx.p.get("prompt_variant") or ""
    name = f"{base}_{version}" + (f"_{variant}" if variant else "") + ".txt"
    path = PROMPTS / name
    if not path.exists():  # debate prompts / fallbacks have no short variant
        path = PROMPTS / f"{base}_{version}.txt"
    raw = path.read_text(encoding="utf-8")
    _, end = quarter_bounds(quarter)
    text = raw.replace("{{QUARTER}}", quarter).replace("{{END_DATE}}", end.isoformat())
    return text, rel(path), sha256_text(raw)


# ------------------------------------------------------------------ validation
def parse_json_text(raw: str):
    try:
        return json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None


def _num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v.strip().rstrip("%"))
        except Exception:
            return None
    return None


def validate(obj, spec: dict, n_articles: int | None = None):
    """spec: key -> (kind, arg, required). Returns (clean_or_None, errors, warnings). Numbers are clipped."""
    errors, warnings = [], []
    if not isinstance(obj, dict):
        return None, ["not a JSON object"], warnings
    clean = {}
    for key, (kind, arg, required) in spec.items():
        if key not in obj or obj[key] is None:
            if required:
                errors.append(f"missing key '{key}'")
            continue
        v = obj[key]
        if kind == "num":
            x = _num(v)
            if x is None:
                errors.append(f"'{key}' not a number")
                continue
            lo, hi = arg
            if x < lo or x > hi:
                warnings.append(f"clipped {key}={x} to [{lo},{hi}]")
                x = min(max(x, lo), hi)
            clean[key] = round(x, 4)
        elif kind == "enum":
            s = str(v).strip().lower()
            if s not in arg:
                errors.append(f"'{key}' must be one of {arg}, got {v!r}")
                continue
            clean[key] = s
        elif kind == "bool":
            if isinstance(v, bool):
                clean[key] = v
            elif str(v).strip().lower() in ("true", "yes"):
                clean[key] = True
            elif str(v).strip().lower() in ("false", "no"):
                clean[key] = False
            else:
                errors.append(f"'{key}' not a bool")
        elif kind == "str":
            s = " ".join(map(str, v)) if isinstance(v, list) else str(v)
            if len(s.split()) > arg * 2:
                warnings.append(f"{key} longer than {arg} words ({len(s.split())})")
            clean[key] = s.strip()
        elif kind == "list":
            clean[key] = [str(x) for x in v] if isinstance(v, list) else [str(v)]
        elif kind == "ids":
            ids = []
            for x in (v if isinstance(v, list) else [v]):
                xn = _num(x)
                if xn is not None and n_articles and 1 <= int(xn) <= n_articles:
                    ids.append(int(xn))
                else:
                    warnings.append(f"dropped invalid article id {x!r}")
            clean[key] = sorted(set(ids))
    return (clean if not errors else None), errors, warnings


F = "num"
SPECS = {
    "inflation": {
        "quarter": ("str", 3, False), "sub_answers": ("list", None, False),
        "inflation_pressure": (F, (-1, 1), True), "direction": ("enum", ("up", "down"), True),
        "confidence": (F, (0, 1), True), "key_drivers": ("list", None, False),
        "evidence_article_ids": ("ids", None, False), "rationale": ("str", 80, True)},
    "unemployment": {
        "quarter": ("str", 3, False), "sub_answers": ("list", None, False),
        "labour_tightness": (F, (-1, 1), True), "implied_inflation_pressure": (F, (-1, 1), True),
        "direction": ("enum", ("up", "down"), True), "confidence": (F, (0, 1), True),
        "key_drivers": ("list", None, False), "evidence_article_ids": ("ids", None, False),
        "rationale": ("str", 80, True)},
    "fundamentals_A": {
        "quarter": ("str", 3, False), "forecast": ("enum", ("up", "down"), True),
        "probability_up": (F, (0, 1), True),
        "allocation": ("enum", ("inflation_hedge", "nominal_duration"), True), "rationale": ("str", 100, True)},
    "fundamentals_B": {
        "quarter": ("str", 3, False), "forecast": ("enum", ("up", "down"), True),
        "probability_up": (F, (0, 1), True), "weight_on_sentiment": (F, (0, 1), True),
        "weight_on_data": (F, (0, 1), True),
        "allocation": ("enum", ("inflation_hedge", "nominal_duration"), True), "rationale": ("str", 100, True)},
    "debate_inflation": {
        "quarter": ("str", 3, False), "agent": ("str", 5, False), "agree": ("bool", None, True),
        "objection": ("str", 60, True), "revised_inflation_pressure": (F, (-1, 1), True)},
    "debate_unemployment": {
        "quarter": ("str", 3, False), "agent": ("str", 5, False), "agree": ("bool", None, True),
        "objection": ("str", 60, True), "revised_implied_inflation_pressure": (F, (-1, 1), True)},
}


def _post_fundamentals(clean: dict, warnings: list) -> None:
    """Keep forecast, probability and allocation internally consistent (flagged, never silent)."""
    f, p = clean["forecast"], clean["probability_up"]
    if (f == "up") != (p > 0.5) and p != 0.5:
        warnings.append(f"probability_up={p} inconsistent with forecast={f}; forecast kept")
    want = "inflation_hedge" if f == "up" else "nominal_duration"
    if clean["allocation"] != want:
        warnings.append(f"allocation {clean['allocation']} inconsistent with forecast={f}; set to {want}")
        clean["allocation"] = want


def make_validator(spec_name: str, n_articles: int | None = None):
    spec = SPECS[spec_name]

    def _v(raw: str):
        obj = parse_json_text(raw)
        clean, errors, warnings = validate(obj, spec, n_articles)
        if clean is not None:
            if spec_name.startswith("fundamentals"):
                _post_fundamentals(clean, warnings)
            if warnings:
                clean["_warnings"] = warnings
        return clean, errors
    return _v


# ------------------------------------------------------------------ generic runner
def run_llm_agent(ctx: Ctx, *, agent: str, quarter: str, config_name: str, stage: str, system_text: str,
                  user_text: str, spec_name: str, prompt_file: str, prompt_sha: str, input_file: str | None,
                  n_articles: int | None = None) -> dict | None:
    """Calls the LLM once (plus one repair attempt) and returns {'output': parsed, 'meta': {...}} or None (dry run)."""
    log = get_logger()
    messages = [{"role": "system", "content": system_text}, {"role": "user", "content": user_text}]
    if ctx.dry_run:
        d = OUTPUTS / ctx.run_id / "dry_run" / quarter
        txt = "\n\n".join(f"### {m['role'].upper()}\n{m['content']}" for m in messages)
        atomic_write_text(d / f"{config_name}_{agent}.txt", txt)
        return None
    validator = make_validator(spec_name, n_articles)
    kw = dict(stage=stage, prompt_file=prompt_file, prompt_sha256=prompt_sha, input_file=input_file,
              validator=validator, refresh=ctx.refresh)
    max_tokens = ctx.p["max_tokens"]
    try:
        r = call_llm(ctx.profile, agent, quarter, config_name, messages, max_tokens, ctx.run_id, attempt=1, **kw)
    except LLMGenerationError as e:
        # The model fell into a repetition loop. One alternative attempt with an explicit brevity instruction.
        log.warning("%s %s %s: generation failed (%s); one retry with a brevity instruction", agent, quarter,
                    config_name, e)
        msgs2 = messages + [{"role": "user", "content": "Keep every field short and do not repeat any text. "
                                                       "Return only the JSON object."}]
        try:
            r = call_llm(ctx.profile, agent, quarter, config_name, msgs2, max_tokens, ctx.run_id, attempt=2, **kw)
        except LLMGenerationError as e2:
            raise AgentFailure(f"{agent} {quarter} {config_name}: generation failed twice ({e2})", None, [str(e2)])
    attempts = [r["cache_key"]]
    if not r["parse_ok"]:
        log.warning("%s %s %s: invalid output (%s); one repair attempt", agent, quarter, config_name, r["errors"])
        msgs2 = messages + [
            {"role": "assistant", "content": r["raw"]},
            {"role": "user", "content": "Your previous reply was not valid JSON matching the schema. "
                                        "Return only the JSON object."}]
        r2 = call_llm(ctx.profile, agent, quarter, config_name, msgs2, max_tokens, ctx.run_id, attempt=2, **kw)
        attempts.append(r2["cache_key"])
        r = r2
        if not r["parse_ok"]:
            raise AgentFailure(f"{agent} {quarter} {config_name}: {r['errors']}", r["raw"], r["errors"])
    out = dict(r["parsed"])
    warnings = out.pop("_warnings", [])
    out["quarter"] = quarter
    meta = {"run_id": ctx.run_id, "profile": ctx.profile, "model": r["model"], "model_digest": model_digest(r["model"]),
            "quarter": quarter, "agent": agent, "config": config_name, "prompt_file": prompt_file,
            "prompt_sha256": prompt_sha, "input_file": input_file, "cache_keys": attempts,
            "calls_log": f"logs/{ctx.run_id}/calls.jsonl (lines with these cache_keys)", "timestamp": now_iso(),
            "attempts": len(attempts), "warnings": warnings, "usage": r["usage"],
            "latency_s": round(r["latency_s"], 2), "cache_hit": r["cache_hit"]}
    return {"meta": meta, "output": out}


def save_agent_file(path: Path, result: dict) -> None:
    atomic_write_json(path, result)


def load_valid(path: Path, spec_name: str) -> dict | None:
    """Return the saved agent file if it exists, parses and passes the schema (otherwise None => recompute)."""
    if not path.exists():
        return None
    try:
        d = read_json(path)
        clean, errors, _ = validate(d["output"], SPECS[spec_name], n_articles=10 ** 6)
        return d if clean is not None else None
    except Exception:
        return None


# ------------------------------------------------------------------ the agents
def compact_signal(kind: str, out: dict) -> dict:
    if kind == "inflation":
        keys = ["inflation_pressure", "direction", "confidence", "key_drivers", "rationale"]
    else:
        keys = ["labour_tightness", "implied_inflation_pressure", "direction", "confidence", "key_drivers",
                "rationale"]
    return {k: out[k] for k in keys if k in out}


class SentimentAgent:
    """Inflation or Unemployment Sentiment Agent: reads one quarter's frozen article block, returns a JSON signal."""

    def __init__(self, kind: str):
        assert kind in ("inflation", "unemployment")
        self.kind = kind
        self.name = f"{kind}_sentiment"

    def input_path(self, ctx: Ctx, quarter: str) -> Path:
        return PROCESSED / "agent_inputs" / ctx.profile / f"{quarter}_{self.kind}.json"

    def out_path(self, ctx: Ctx, quarter: str) -> Path:
        return OUTPUTS / ctx.run_id / "sentiment" / quarter / f"{self.name}.json"

    def run(self, ctx: Ctx, quarter: str) -> dict | None:
        inp = read_json(self.input_path(ctx, quarter))
        system, pfile, psha = load_prompt(self.kind, quarter, ctx)
        user = f"US NEWS ARTICLES PUBLISHED IN {quarter} (numbered, Guardian relevance order):\n{inp['text_block']}"
        return run_llm_agent(ctx, agent=self.name, quarter=quarter, config_name="shared", stage="run_sentiment",
                             system_text=system, user_text=user, spec_name=self.kind, prompt_file=pfile,
                             prompt_sha=psha, input_file=rel(self.input_path(ctx, quarter)),
                             n_articles=len(inp["articles"]))


class FundamentalsAgent:
    """Economic Fundamentals ('Valuation') agent: draft -> (debate) -> final forecast + allocation."""
    name = "economic_fundamentals"

    def __init__(self, config: str):
        assert config in ("A", "B")
        self.config = config

    def _signals_text(self, sentiment: dict | None) -> str:
        if sentiment is None:
            return "<<signals of the two sentiment agents are inserted here at run time>>"
        i = compact_signal("inflation", sentiment["inflation"]["output"])
        u = compact_signal("unemployment", sentiment["unemployment"]["output"])
        return ("SENTIMENT SIGNALS\nInflation Sentiment Agent: " + json.dumps(i, ensure_ascii=False) +
                "\nUnemployment Sentiment Agent: " + json.dumps(u, ensure_ascii=False))

    def _fred_text(self, ctx: Ctx, quarter: str) -> tuple[str, str | None]:
        if self.config == "A":
            return "", None  # configuration A: FRED fields removed from the prompt entirely
        p = PROCESSED / "agent_inputs" / ctx.profile / f"{quarter}_fundamentals.json"
        return "\n\n" + read_json(p)["table_text"], rel(p)

    def _prompt(self, ctx, quarter):
        return load_prompt(f"fundamentals_{self.config}", quarter, ctx)

    def _spec(self):
        return f"fundamentals_{self.config}"

    def _run(self, ctx, quarter, user, stage_agent, input_file):
        system, pfile, psha = self._prompt(ctx, quarter)
        return run_llm_agent(ctx, agent=stage_agent, quarter=quarter, config_name=self.config,
                             stage="run_fundamentals", system_text=system, user_text=user,
                             spec_name=self._spec(), prompt_file=pfile, prompt_sha=psha, input_file=input_file)

    def draft(self, ctx: Ctx, quarter: str, sentiment: dict | None):
        fred, ifile = self._fred_text(ctx, quarter)
        user = self._signals_text(sentiment) + fred + "\n\nProduce your DRAFT forecast now."
        return self._run(ctx, quarter, user, "fundamentals_draft", ifile)

    def final(self, ctx: Ctx, quarter: str, sentiment: dict | None, draft: dict | None, debate: dict | None):
        fred, ifile = self._fred_text(ctx, quarter)
        user = self._signals_text(sentiment) + fred
        if draft is not None:
            user += "\n\nYOUR DRAFT FORECAST:\n" + json.dumps(draft["output"], ensure_ascii=False)
            if debate:
                user += "\n\nDEBATE ROUND (one turn, objections from the sentiment agents):"
                for k, d in debate.items():
                    user += f"\n- {k}: {json.dumps(d['output'], ensure_ascii=False)}"
            user += "\n\nTake the objections into account and issue your FINAL forecast and allocation now."
        else:
            user += "\n\nIssue your forecast and allocation now."
        return self._run(ctx, quarter, user, "fundamentals_final", ifile)


class DebateAgent:
    """One debate turn by a sentiment agent: sees its own earlier signal and the draft, may object in <=60 words."""

    def __init__(self, kind: str):
        self.kind = kind
        self.name = f"debate_{kind}"

    def run(self, ctx: Ctx, quarter: str, config: str, sentiment: dict | None, draft: dict | None):
        system, pfile, psha = load_prompt(f"debate_{self.kind}", quarter, ctx)
        own = "<<your earlier signal>>" if sentiment is None else json.dumps(
            compact_signal(self.kind, sentiment[self.kind]["output"]), ensure_ascii=False)
        dr = "<<draft forecast>>" if draft is None else json.dumps(draft["output"], ensure_ascii=False)
        user = f"YOUR EARLIER SIGNAL:\n{own}\n\nDRAFT FORECAST BY THE ECONOMIC FUNDAMENTALS AGENT:\n{dr}"
        return run_llm_agent(ctx, agent=self.name, quarter=quarter, config_name=config, stage="run_fundamentals",
                             system_text=system, user_text=user, spec_name=f"debate_{self.kind}", prompt_file=pfile,
                             prompt_sha=psha, input_file=None)
