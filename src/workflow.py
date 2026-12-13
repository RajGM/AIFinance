"""Orchestration: hand-off -> draft -> one debate round -> final, for configurations A and B. Resumable.

Plain Python orchestrator (AlphaAgents-style); every agent calls the LLM only through llm.call_llm()."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import requests

import llm
from agents import (AgentFailure, Ctx, DebateAgent, FundamentalsAgent, SentimentAgent, load_valid, save_agent_file)
from common import (CONFIG_PATH, LOGS, MANIFEST, OUTPUTS, PROMPTS, append_jsonl, atomic_write_json, get_logger,
                    load_config, now_iso, read_json, sha256_file, sha256_text)
from llm import LLMUnavailable

SENT_AGENTS = [SentimentAgent("inflation"), SentimentAgent("unemployment")]


# ------------------------------------------------------------------ manifest
def _pkgs() -> dict:
    out = {}
    for p in ["pandas", "numpy", "scipy", "matplotlib", "openai", "requests", "pyyaml", "python-dotenv", "tqdm"]:
        try:
            out[p] = metadata.version(p)
        except Exception:
            pass
    return out


def _ollama_version() -> str | None:
    try:
        u = llm.base_url().rsplit("/v1", 1)[0]
        return requests.get(f"{u}/api/version", timeout=5).json().get("version")
    except Exception:
        return None


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=CONFIG_PATH.parent,
                              timeout=5).stdout.strip() or None
    except Exception:
        return None


def manifest_path(run_id: str) -> Path:
    return LOGS / run_id / "run_manifest.json"


def start_manifest(ctx: Ctx) -> None:
    cfg = load_config()
    mp = manifest_path(ctx.run_id)
    old = read_json(mp) if mp.exists() else {}
    model = ctx.p["model"]
    m = {**old, "run_id": ctx.run_id, "profile": ctx.profile, "started": old.get("started", now_iso()),
         "last_started": now_iso(), "finished": None, "git_commit": _git_commit(),
         "config_yaml_sha256": sha256_file(CONFIG_PATH),
         "config_snapshot": {"llm": cfg["llm"], "profile": ctx.p, "prompts": cfg["prompts"]},
         "models": {**old.get("models", {}), model: llm.model_digest(model)}, "ollama_version": _ollama_version(),
         "python": sys.version.split()[0], "packages": _pkgs(),
         "machine": f"Surface Laptop, Snapdragon X2 Plus ({platform.machine()}), 16 GB RAM, CPU only",
         "prompt_files": {f"prompts/{p.name}": sha256_file(p) for p in sorted(PROMPTS.glob("*.txt"))},
         "data_manifest_sha256": sha256_file(MANIFEST) if MANIFEST.exists() else None,
         "seed": cfg["llm"]["seed"]}
    atomic_write_json(mp, m)


def finish_manifest(ctx: Ctx, counts: dict) -> None:
    mp = manifest_path(ctx.run_id)
    m = read_json(mp) if mp.exists() else {}
    m["finished"] = now_iso()
    m["counts"] = {**m.get("counts", {}), **counts}
    m["llm_stats_last_session"] = dict(llm.STATS)
    atomic_write_json(mp, m)


# ------------------------------------------------------------------ helpers
def _fail(ctx: Ctx, stage: str, quarter: str, agent: str, e: AgentFailure) -> None:
    append_jsonl(LOGS / ctx.run_id / "failures.jsonl", {
        "ts": now_iso(), "stage": stage, "quarter": quarter, "agent": agent, "error": str(e),
        "schema_errors": getattr(e, "errors", []), "raw_output": getattr(e, "raw", None)})
    get_logger().error("FAILED %s %s %s: %s", stage, quarter, agent, e)


def _eta(done_live: int, remaining_calls: int) -> str:
    if llm.STATS["live_calls"] == 0:
        return "n/a"
    mean = llm.STATS["llm_seconds"] / llm.STATS["live_calls"]
    return f"{remaining_calls * mean / 60:.0f} min"


def sentiment_path(ctx: Ctx, q: str, agent: SentimentAgent) -> Path:
    return agent.out_path(ctx, q)


def load_sentiment(ctx: Ctx, q: str) -> dict | None:
    out = {}
    for a in SENT_AGENTS:
        d = load_valid(a.out_path(ctx, q), a.kind)
        if d is None:
            return None
        out[a.kind] = d
    return out


def final_path(ctx: Ctx, cfg: str, q: str) -> Path:
    return OUTPUTS / ctx.run_id / f"config_{cfg}" / q / "final.json"


def progress(ctx: Ctx, quarters: list[str]) -> dict:
    prog = {}
    for c in ctx.p["configs"]:
        prog[c] = sum(1 for q in quarters if load_valid(final_path(ctx, c, q), f"fundamentals_{c}"))
    return prog


# ------------------------------------------------------------------ stages
def run_sentiment(ctx: Ctx, quarters: list[str]) -> dict:
    log = get_logger()
    done = skipped = failed = 0
    todo = [(q, a) for q in quarters for a in SENT_AGENTS
            if ctx.refresh or ctx.dry_run or load_valid(a.out_path(ctx, q), a.kind) is None]
    log.info("run_sentiment[%s]: %d of %d agent-quarters to do", ctx.run_id, len(todo), len(quarters) * 2)
    skipped = len(quarters) * 2 - len(todo)
    for i, (q, a) in enumerate(todo, 1):
        log.info("sentiment %s %s (%d/%d, ETA %s)", q, a.name, i, len(todo), _eta(done, len(todo) - i + 1))
        try:
            res = a.run(ctx, q)
        except (AgentFailure, LLMUnavailable) as e:
            _fail(ctx, "run_sentiment", q, a.name, e)
            failed += 1
            continue
        if res is not None:
            save_agent_file(a.out_path(ctx, q), res)
            done += 1
    return {"done": done, "skipped": skipped, "failed": failed}


def run_fundamentals(ctx: Ctx, quarters: list[str]) -> dict:
    log = get_logger()
    done = skipped = failed = 0
    prog = progress(ctx, quarters)
    log.info("run_fundamentals[%s]: done %s of %d quarters per config", ctx.run_id,
             ", ".join(f"{c}={n}" for c, n in prog.items()), len(quarters))
    for cfg in ctx.p["configs"]:
        fa = FundamentalsAgent(cfg)
        spec = f"fundamentals_{cfg}"
        for q in quarters:
            fp = final_path(ctx, cfg, q)
            if not ctx.refresh and not ctx.dry_run and load_valid(fp, spec):
                skipped += 1
                continue
            sent = load_sentiment(ctx, q)
            if sent is None and not ctx.dry_run:
                log.warning("skip %s config %s: sentiment outputs missing/invalid", q, cfg)
                failed += 1
                continue
            base = OUTPUTS / ctx.run_id / f"config_{cfg}" / q
            log.info("fundamentals %s config %s", q, cfg)
            try:
                draft = deb = None
                if ctx.p["debate"]:
                    dp = base / "fundamentals_draft.json"
                    draft = None if ctx.refresh else load_valid(dp, spec)
                    if draft is None:
                        draft = fa.draft(ctx, q, sent)
                        if draft is not None:
                            save_agent_file(dp, draft)
                    deb = {}
                    for kind in ("inflation", "unemployment"):
                        dpath = base / f"debate_{kind}.json"
                        dspec = f"debate_{kind}"
                        d = None if ctx.refresh else load_valid(dpath, dspec)
                        if d is None:
                            d = DebateAgent(kind).run(ctx, q, cfg, sent, draft)
                            if d is not None:
                                save_agent_file(dpath, d)
                        if d is not None:
                            deb[f"{kind}_sentiment_agent"] = d
                fin = fa.final(ctx, q, sent, draft, deb or None)
                if fin is not None:
                    fin["output"]["debate_round"] = bool(ctx.p["debate"])
                    save_agent_file(fp, fin)
                    done += 1
            except (AgentFailure, LLMUnavailable) as e:
                _fail(ctx, "run_fundamentals", q, f"config_{cfg}", e)
                failed += 1
    return {"done": done, "skipped": skipped, "failed": failed}


def summary(ctx: Ctx, quarters: list[str]) -> dict:
    log = get_logger()
    prog = progress(ctx, quarters)
    fails = 0
    fp = LOGS / ctx.run_id / "failures.jsonl"
    if fp.exists():
        fails = sum(1 for _ in open(fp, encoding="utf-8"))
    s = llm.STATS
    mean = s["llm_seconds"] / s["live_calls"] if s["live_calls"] else 0.0
    counts = {**{f"quarters_done_{c}": n for c, n in prog.items()}, "quarters_total": len(quarters),
              "failures": fails}
    log.info("SUMMARY %s: done %s of %d; failures logged %d; LLM calls %d (cache hits %d, live %d); "
             "total LLM time %.0fs; mean latency %.1fs; parse failures %d", ctx.run_id, prog, len(quarters), fails,
             s["calls"], s["cache_hits"], s["live_calls"], s["llm_seconds"], mean, s["parse_failures"])
    return counts
