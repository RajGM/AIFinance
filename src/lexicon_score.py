"""Stage (optional cross-check, Week 1/2): score the SAME headlines the agents saw with VADER (lexicon) and, if
installed, ProsusAI/finbert. Output data/processed/lexicon_scores.csv: quarterly mean tone per agent.
Tone is NOT inflation direction (Loughran & McDonald 2011), which is what the correlation tables will show."""
from __future__ import annotations

import pandas as pd

from common import PROCESSED, atomic_write_text, get_logger, load_config, read_json, study_quarters


def _finbert():
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
        mod = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").eval()
        labels = [mod.config.id2label[i].lower() for i in range(mod.config.num_labels)]

        def score(texts):
            out = []
            for i in range(0, len(texts), 16):
                enc = tok(texts[i:i + 16], padding=True, truncation=True, max_length=128, return_tensors="pt")
                with torch.no_grad():
                    p = torch.softmax(mod(**enc).logits, dim=-1).numpy()
                for row in p:
                    d = dict(zip(labels, row))
                    out.append(float(d["positive"] - d["negative"]))
            return out
        return score
    except Exception as e:  # torch/transformers/model download not available
        get_logger().warning("FinBERT unavailable (%s); VADER only", e)
        return None


def run(profile: str = "main") -> None:
    log = get_logger()
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    vader = SentimentIntensityAnalyzer()
    fin = _finbert()
    rows = []
    for agent in load_config()["guardian"]["queries"]:
        for q in study_quarters():
            p = PROCESSED / "agent_inputs" / profile / f"{q}_{agent}.json"
            if not p.exists():
                continue
            heads = [a["headline"] for a in read_json(p)["articles"]]
            if not heads:
                continue
            v = [vader.polarity_scores(h)["compound"] for h in heads]
            row = {"quarter": q, "agent": agent, "n_headlines": len(heads), "vader_mean": sum(v) / len(v)}
            if fin:
                f = fin(heads)
                row["finbert_mean"] = sum(f) / len(f)
            rows.append(row)
    df = pd.DataFrame(rows)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(PROCESSED / "lexicon_scores.csv", index=False, lineterminator="\n")
    log.info("lexicon_score: %d agent-quarters scored (finbert=%s)", len(df), bool(fin))


if __name__ == "__main__":
    from common import load_env, setup_logging
    load_env()
    setup_logging(None)
    run()
