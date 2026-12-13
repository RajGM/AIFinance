"""Print the key result tables (inspection helper; reads results/ only)."""
import json
import sys
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
run = sys.argv[1] if len(sys.argv) > 1 else "main_1"
print(pd.read_csv(R / "results" / "metrics_all.csv")[["key", "n", "n_correct", "accuracy", "balanced_acc", "binom_p", "brier", "sharpe", "acc_pre_cutoff", "n_pre", "acc_post_cutoff", "n_post", "accuracy_qoq_target"]].round(3).to_string(index=False))
print(pd.read_csv(R / "results" / run / "rq2_table.csv").round(2).to_string(index=False))
print(pd.read_csv(R / "results" / run / "rq2_stats.csv").round(3).to_string(index=False))
f = pd.read_csv(R / "results" / run / "forecasts.csv")
print(f.pivot(index="quarter", columns="config", values="forecast").join(f[f.config == "A"].set_index("quarter")["actual_up"]))
print(f[f.config.isin(["A", "B"])].groupby("config").prob_up.describe().round(3))
for r in ("main_1", "clean_1"):
    p = R / "outputs" / r / "leakage_probe.json"
    if p.exists():
        d = json.loads(p.read_text())
        print(r, d["n_answered"], d["n_unknown"], d["mean_abs_error"])
        print(pd.DataFrame(d["rows"])[["quarter", "model_answer", "actual_pi_yoy", "abs_error", "comment"]].to_string(index=False))
