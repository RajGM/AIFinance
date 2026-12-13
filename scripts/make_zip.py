"""Build the submission ZIP (no .env, no virtualenv, no git data, no API keys)."""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT.parent / "AIFinance_submission.zip"
INCLUDE_DIRS = ["src", "prompts", "scripts", "data", "outputs", "logs", "results", "cache", "essay"]
INCLUDE_FILES = ["README.md", "requirements.txt", "config.yaml", ".env.example", ".gitignore", "run_all.py"]
SKIP_PARTS = {"__pycache__", ".git", ".venv"}

n = 0
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for f in INCLUDE_FILES:
        z.write(ROOT / f, f"AIFinance/{f}")
        n += 1
    for d in INCLUDE_DIRS:
        for p in sorted((ROOT / d).rglob("*")):
            if p.is_file() and not (set(p.parts) & SKIP_PARTS) and p.suffix != ".tmp" and p.name != ".env":
                z.write(p, f"AIFinance/{p.relative_to(ROOT).as_posix()}")
                n += 1
print(n, "files ->", OUT, round(OUT.stat().st_size / 1e6, 1), "MB")
