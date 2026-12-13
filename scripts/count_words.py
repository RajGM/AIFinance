"""Approximate body word count of the LaTeX essay (excludes title, tables, figures, captions, references)."""
import re
import sys
from pathlib import Path

p = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "6b1ed8e1309446913cf8101a" / "main.tex")
t = p.read_text(encoding="utf-8")
t = t.split(r"\begin{document}")[1].split(r"\bibliographystyle")[0]
t = re.sub(r"(?m)^\s*%.*$", "", t)
for env in ("table", "figure"):
    t = re.sub(r"\\begin\{%s\}.*?\\end\{%s\}" % (env, env), "", t, flags=re.S)
t = re.sub(r"\\maketitle|\\vspace\{[^}]*\}", "", t)
t = re.sub(r"\\begin\{center\}.*?\\end\{center\}", "", t, flags=re.S)
t = re.sub(r"\\(cite[tp]?|ref|label)\{[^}]*\}", " X ", t)
t = re.sub(r"\\[A-Za-z]+\*?\{?", " ", t)
t = re.sub(r"\$[^$]*\$", " M ", t)
t = re.sub(r"[{}\\~]", " ", t)
words = [w for w in re.split(r"\s+", t) if re.search(r"[A-Za-z0-9]", w)]
print(len(words))
