"""Shared helpers: config, logging, atomic writes, hashing, quarter arithmetic, data manifest."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config.yaml"
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
MANIFEST = DATA / "manifest.json"
OUTPUTS = ROOT / "outputs"
LOGS = ROOT / "logs"
RESULTS = ROOT / "results"
CACHE = ROOT / "cache" / "llm"
PROMPTS = ROOT / "prompts"

_CFG = None
_OVERRIDES: dict = {}


def load_env() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except Exception:  # dotenv optional
        pass


def set_overrides(**kw) -> None:
    """Command-line overrides (e.g. seed) that are written into the run manifest."""
    _OVERRIDES.update({k: v for k, v in kw.items() if v is not None})


def load_config() -> dict:
    global _CFG
    if _CFG is None:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            _CFG = yaml.safe_load(f)
        if "seed" in _OVERRIDES:
            _CFG["llm"]["seed"] = int(_OVERRIDES["seed"])
    return _CFG


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------- hashing / IO
def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    for i in range(10):  # Windows: a scanner/indexer can briefly lock the target
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == 9:
                raise
            import time
            time.sleep(0.5 * (i + 1))


def atomic_write_json(path: Path, obj) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def append_jsonl(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")


def redact(text: str) -> str:
    """Never let an API key reach a saved file or a log line."""
    return re.sub(r"(api[_-]key=)[^&\s\"']+", r"\1REDACTED", str(text), flags=re.I)


# ---------------------------------------------------------------- quarters
def parse_quarter(q: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d{4})Q([1-4])", q)
    if not m:
        raise ValueError(f"bad quarter {q}")
    return int(m.group(1)), int(m.group(2))


def quarter_bounds(q: str) -> tuple[date, date]:
    y, n = parse_quarter(q)
    start = date(y, 3 * (n - 1) + 1, 1)
    end_month = 3 * n
    end_day = {3: 31, 6: 30, 9: 30, 12: 31}[end_month]
    return start, date(y, end_month, end_day)


def quarters_between(first: str, last: str) -> list[str]:
    y, n = parse_quarter(first)
    ly, ln = parse_quarter(last)
    out = []
    while (y, n) <= (ly, ln):
        out.append(f"{y}Q{n}")
        n += 1
        if n == 5:
            y, n = y + 1, 1
    return out


def next_quarter(q: str) -> str:
    y, n = parse_quarter(q)
    return f"{y}Q{n + 1}" if n < 4 else f"{y + 1}Q1"


def study_quarters(subset: str | None = None) -> list[str]:
    cfg = load_config()
    qs = quarters_between(cfg["period"]["first_quarter"], cfg["period"]["last_quarter"])
    if subset:
        wanted = [s.strip() for s in subset.split(",") if s.strip()]
        bad = [w for w in wanted if w not in qs]
        if bad:
            raise ValueError(f"quarters outside study period: {bad}")
        qs = [q for q in qs if q in wanted]
    return qs


# ---------------------------------------------------------------- logging
def setup_logging(run_id: str | None, name: str = "aif") -> logging.Logger:
    """INFO to console, DEBUG to logs/{run_id}/run.log (data stages use logs/data/run.log)."""
    log_dir = LOGS / (run_id or "data")
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    target = str(log_dir / "run.log")
    have_file = any(isinstance(h, logging.FileHandler) and h.baseFilename == str(Path(target).resolve())
                    for h in logger.handlers)
    if not have_file:
        for h in list(logger.handlers):
            if isinstance(h, logging.FileHandler):
                logger.removeHandler(h)
        fh = logging.FileHandler(target, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(fh)
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in logger.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setLevel(logging.INFO)
        sh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
        logger.addHandler(sh)
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger("aif")


# ---------------------------------------------------------------- data manifest
def register_manifest(entry: dict) -> None:
    """One entry per raw file. Replaces an existing entry for the same file."""
    DATA.mkdir(parents=True, exist_ok=True)
    m = read_json(MANIFEST) if MANIFEST.exists() else {"files": []}
    m["files"] = [e for e in m["files"] if e.get("file") != entry["file"]]
    m["files"].append(entry)
    m["files"].sort(key=lambda e: e["file"])
    m["updated"] = now_iso()
    atomic_write_json(MANIFEST, m)


def rel(path: Path) -> str:
    return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")
