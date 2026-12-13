"""The ONLY place that calls the LLM: cache + log + retry.

Every attempt (cache hit, success, parse failure, connection error) appends one line to logs/{run_id}/calls.jsonl.
Responses are cached by a hash of the exact request (model, messages, temperature, seed, max_tokens), so a prompt
change automatically gives new cache keys, and a crashed or repeated run never recomputes a finished call."""
from __future__ import annotations

import json
import os
import time
from typing import Callable
from urllib.parse import urlparse

import requests

from common import (CACHE, LOGS, append_jsonl, atomic_write_json, get_logger, load_config, now_iso, read_json,
                    sha256_text)

_client = None
_digests: dict[str, str] = {}
STATS = {"calls": 0, "cache_hits": 0, "live_calls": 0, "llm_seconds": 0.0, "parse_failures": 0, "errors": 0}


class LLMUnavailable(RuntimeError):
    pass


class LLMGenerationError(RuntimeError):
    """Deterministic generation failure (Ollama 'token repeat limit reached'): retrying the identical request cannot
    help (temperature 0, fixed seed), so it is raised at once and handled by the agent layer."""


def base_url() -> str:
    cfg = load_config()["llm"]
    return os.environ.get(cfg["base_url_env"], cfg["base_url_default"])


def get_client():
    global _client
    if _client is None:
        from openai import OpenAI
        cfg = load_config()["llm"]
        _client = OpenAI(base_url=base_url(), api_key=os.environ.get(cfg["api_key_env"], "ollama"),
                         timeout=cfg["request_timeout_s"], max_retries=0)
    return _client


def model_digest(model: str) -> str | None:
    """Digest of the local Ollama model (recorded for reproducibility)."""
    if model in _digests:
        return _digests[model]
    try:
        u = urlparse(base_url())
        r = requests.get(f"{u.scheme}://{u.netloc}/api/tags", timeout=10)
        for m in r.json().get("models", []):
            _digests[m["name"]] = m.get("digest")
    except Exception:
        pass
    return _digests.get(model)


def cache_key(model: str, messages: list, max_tokens: int, temperature: float, seed: int) -> str:
    return sha256_text(json.dumps({"model": model, "messages": messages, "temperature": temperature,
                                   "seed": seed, "max_tokens": max_tokens}, sort_keys=True, ensure_ascii=False))


def call_llm(profile: str, agent: str, quarter: str | None, config_name: str, messages: list, max_tokens: int,
             run_id: str, *, stage: str, prompt_file: str | None = None, prompt_sha256: str | None = None,
             input_file: str | None = None, validator: Callable | None = None, refresh: bool = False,
             attempt: int = 1) -> dict:
    """validator(raw_text) -> (parsed_or_None, errors:list[str]). Returns a dict describing the call."""
    log = get_logger()
    cfg = load_config()
    lc = cfg["llm"]
    model = cfg["profiles"][profile]["model"]
    temperature, seed = lc["temperature"], lc["seed"]
    key = cache_key(model, messages, max_tokens, temperature, seed)
    cpath = CACHE / f"{key}.json"
    STATS["calls"] += 1
    cached = None
    if cpath.exists() and not refresh:
        try:
            cached = read_json(cpath)
        except Exception:
            cached = None

    base = {"ts": now_iso(), "run_id": run_id, "profile": profile, "model": model, "model_digest": model_digest(model),
            "stage": stage, "config": config_name, "quarter": quarter, "agent": agent, "attempt": attempt,
            "cache_key": key, "prompt_file": prompt_file, "prompt_sha256": prompt_sha256, "input_file": input_file,
            "messages": messages, "temperature": temperature, "seed": seed, "max_tokens": max_tokens}

    if cached is not None:
        STATS["cache_hits"] += 1
        raw, usage, finish = cached["raw_output"], cached["usage"], cached.get("finish_reason")
        latency, hit = 0.0, True
        orig_latency = cached.get("latency_s")
    else:
        hit, orig_latency = False, None
        raw = usage = finish = None
        err = None
        for i in range(lc["max_retries"] + 1):
            t0 = time.time()
            try:
                resp = get_client().chat.completions.create(
                    model=model, messages=messages, temperature=temperature, seed=seed, max_tokens=max_tokens,
                    response_format={"type": "json_object"})
                latency = time.time() - t0
                raw = resp.choices[0].message.content or ""
                finish = resp.choices[0].finish_reason
                usage = {"prompt_tokens": resp.usage.prompt_tokens, "completion_tokens": resp.usage.completion_tokens}
                err = None
                break
            except Exception as e:  # connection error, timeout, 5xx
                err = f"{type(e).__name__}: {e}"
                STATS["errors"] += 1
                append_jsonl(LOGS / run_id / "calls.jsonl", {**base, "cache_hit": False, "parse_ok": False,
                                                             "error": err, "retry": i + 1})
                if "token repeat limit" in err:
                    raise LLMGenerationError(err)
                if i < lc["max_retries"]:
                    wait = lc["retry_backoff_s"][min(i, len(lc["retry_backoff_s"]) - 1)]
                    log.warning("LLM call failed (%s); retry %d/%d in %ss", err, i + 1, lc["max_retries"], wait)
                    time.sleep(wait)
        if err is not None:
            raise LLMUnavailable(err)
        STATS["live_calls"] += 1
        STATS["llm_seconds"] += latency
        atomic_write_json(cpath, {"cache_key": key, "model": model, "request": {"messages": messages,
                                  "temperature": temperature, "seed": seed, "max_tokens": max_tokens},
                                  "raw_output": raw, "usage": usage, "finish_reason": finish,
                                  "latency_s": round(latency, 2), "created": now_iso()})

    # Ollama silently truncates over-long prompts: compare the reported prompt size with our own estimate.
    est = sum(len(m["content"]) for m in messages) / 3.8
    warn = None
    if usage["prompt_tokens"] < 0.5 * est or usage["prompt_tokens"] >= lc["context_length"] - 16:
        warn = f"possible prompt truncation: prompt_tokens={usage['prompt_tokens']} est={est:.0f}"
        log.warning("%s %s %s: %s", agent, quarter, config_name, warn)

    parsed, errors = (validator(raw) if validator else (None, []))
    parse_ok = bool(parsed is not None and not errors) if validator else True
    if validator and not parse_ok:
        STATS["parse_failures"] += 1
    entry = {**base, "cache_hit": hit, "raw_output": raw, "parsed_output": parsed, "parse_ok": parse_ok,
             "schema_errors": errors, "prompt_tokens": usage["prompt_tokens"],
             "completion_tokens": usage["completion_tokens"], "finish_reason": finish,
             "latency_s": round(latency, 2), "original_latency_s": orig_latency, "truncation_warning": warn,
             "error": None}
    append_jsonl(LOGS / run_id / "calls.jsonl", entry)
    log.debug("call %s %s %s attempt=%d hit=%s parse_ok=%s tok=%s/%s %.1fs", agent, quarter, config_name, attempt,
              hit, parse_ok, usage["prompt_tokens"], usage["completion_tokens"], latency)
    return {"raw": raw, "parsed": parsed, "errors": errors, "parse_ok": parse_ok, "cache_key": key, "cache_hit": hit,
            "usage": usage, "latency_s": latency, "finish_reason": finish, "model": model}
