"""Stage: back-test. Reads ONLY outputs/{run_id}/ and data/processed/; writes ONLY results/.

  results/{run_id}/forecasts.csv          quarter, profile, config, forecast, prob_up, allocation, actual_up, correct
  results/{run_id}/metrics.csv            accuracy, balanced accuracy, binomial p, Brier, Sharpe, pre/post-cutoff
  results/{run_id}/backtest_details.csv   per-quarter position, change in breakeven, strategy return (checkable by hand)
  results/{run_id}/rq2_table.csv          quarter-by-quarter sentiment vs FRED comparison
  results/{run_id}/rq2_stats.csv          correlations (news reacts to data? leads data?)
  results/{run_id}/robustness.csv         same accuracies against QoQ-annualised target
  results/metrics_all.csv                 all runs together"""
from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd
from scipy import stats

from common import (OUTPUTS, PROCESSED, RESULTS, atomic_write_json, get_logger, load_config, load_env, read_json,
                    setup_logging, study_quarters)

MODEL_NAME = {"main": "Llama 3.2 3B", "clean": "Llama 2 7B, pre-2023 cutoff", "big": "Llama 3.1 8B"}
CFG_NAME = {"A": "A. Sentiment-only", "B": "B. Combined"}


# ------------------------------------------------------------------ loading
def load_forecasts(run_id: str, profile: str, quarters: list[str]) -> pd.DataFrame:
    rows = []
    for c in load_config()["profiles"][profile]["configs"]:
        for q in quarters:
            p = OUTPUTS / run_id / f"config_{c}" / q / "final.json"
            if p.exists():
                o = read_json(p)["output"]
                rows.append({"quarter": q, "config": c, "forecast": o["forecast"], "prob_up": o["probability_up"],
                             "allocation": o["allocation"]})
    return pd.DataFrame(rows, columns=["quarter", "config", "forecast", "prob_up", "allocation"])


def load_sentiment(run_id: str, quarters: list[str]) -> pd.DataFrame:
    rows = []
    for q in quarters:
        pi = OUTPUTS / run_id / "sentiment" / q / "inflation_sentiment.json"
        pu = OUTPUTS / run_id / "sentiment" / q / "unemployment_sentiment.json"
        if pi.exists() and pu.exists():
            i, u = read_json(pi)["output"], read_json(pu)["output"]
            rows.append({"quarter": q, "infl_pressure": i["inflation_pressure"], "infl_direction": i["direction"],
                         "infl_confidence": i["confidence"], "labour_tight": u["labour_tightness"],
                         "implied_pressure": u["implied_inflation_pressure"], "unemp_direction": u["direction"],
                         "unemp_confidence": u["confidence"]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ metrics
def sharpe(rets: pd.Series, ppy: int) -> float:
    r = rets.dropna()
    if len(r) < 3 or r.std(ddof=1) == 0:
        return float("nan")
    return float(r.mean() / r.std(ddof=1) * math.sqrt(ppy))


def metrics_for(df: pd.DataFrame, ppy: int) -> dict:
    """df columns: pred_up (bool), actual_up (bool), prob_up (float|nan), ret_bp (float|nan)."""
    n = len(df)
    k = int((df.pred_up == df.actual_up).sum())
    pos, neg = df[df.actual_up], df[~df.actual_up]
    tpr = (pos.pred_up).mean() if len(pos) else np.nan
    tnr = (~neg.pred_up).mean() if len(neg) else np.nan
    bal = np.nanmean([tpr, tnr])
    out = {"n": n, "n_correct": k, "accuracy": k / n if n else np.nan, "balanced_acc": bal,
           "binom_p": stats.binomtest(k, n, 0.5).pvalue if n else np.nan,
           "tp": int((df.pred_up & df.actual_up).sum()), "fp": int((df.pred_up & ~df.actual_up).sum()),
           "fn": int((~df.pred_up & df.actual_up).sum()), "tn": int((~df.pred_up & ~df.actual_up).sum()),
           "brier": float(((df.prob_up - df.actual_up.astype(float)) ** 2).mean()) if df.prob_up.notna().all() and n else np.nan,
           "sharpe": sharpe(df.ret_bp, ppy), "mean_ret_bp": float(df.ret_bp.mean()) if n else np.nan}
    return out


def cutoff_split(df: pd.DataFrame, cutoff: str) -> dict:
    pre, post = df[df.quarter <= cutoff], df[df.quarter > cutoff]
    f = lambda d: float((d.pred_up == d.actual_up).mean()) if len(d) else np.nan
    return {"acc_pre_cutoff": f(pre), "n_pre": len(pre), "acc_post_cutoff": f(post), "n_post": len(post)}


# ------------------------------------------------------------------ main
def backtest(run_id: str, profile: str, quarters: list[str]) -> None:
    log = get_logger()
    cfg = load_config()
    ppy = cfg["backtest"]["periods_per_year"]
    win = cfg["backtest"]["rolling_window"]
    cutoff = cfg["profiles"][profile]["knowledge_cutoff"]
    model = MODEL_NAME[profile]
    outdir = RESULTS / run_id
    outdir.mkdir(parents=True, exist_ok=True)

    q = pd.read_csv(PROCESSED / "quarterly.csv", index_col=0)
    fc = load_forecasts(run_id, profile, quarters)
    sent = load_sentiment(run_id, quarters)

    base = q.loc[quarters, ["pi_yoy", "pi_prev", "d_pi", "pi_next", "target_up", "d_be_next_bp", "target_up_qoq",
                            "unrate_avg", "d_unrate"]].copy()
    base["actual_up"] = base["target_up"].astype(bool)
    base["actual_up_qoq"] = base["target_up_qoq"].astype(bool)
    base["d_pi_next"] = base["pi_next"] - base["pi_yoy"]
    base.index.name = "quarter"
    base = base.reset_index()

    # ---- prediction tables per strategy (LLM configs + non-LLM baselines)
    strategies: dict[str, pd.DataFrame] = {}
    for c in cfg["profiles"][profile]["configs"]:
        sub = fc[fc.config == c].merge(base, on="quarter")
        if len(sub):
            sub = sub.assign(pred_up=sub.forecast == "up", prob_up=sub.prob_up, alloc_up=sub.allocation == "inflation_hedge")
            strategies[c] = sub
    persistence = base.assign(pred_up=base.d_pi > 0, prob_up=np.nan, alloc_up=base.d_pi > 0)
    persistence["pred_up"] = persistence["alloc_up"] = persistence["pred_up"].astype(bool)
    strategies["persistence"] = persistence
    majority_up = bool(base.actual_up.mean() >= 0.5)
    strategies["majority"] = base.assign(pred_up=majority_up, prob_up=np.nan, alloc_up=majority_up)
    if len(sent):
        w = cfg["baselines"]["rule_weights"]
        s = base.merge(sent, on="quarter")
        comp = w["inflation_pressure"] * s.infl_pressure + w["implied_inflation_pressure"] * s.implied_pressure
        strategies["rule_sentiment"] = s.assign(composite=comp, pred_up=comp > 0, prob_up=np.nan, alloc_up=comp > 0)
        strategies["infl_signal"] = s.assign(pred_up=s.infl_pressure > 0, prob_up=np.nan, alloc_up=s.infl_pressure > 0)
        strategies["unemp_signal"] = s.assign(pred_up=s.implied_pressure > 0, prob_up=np.nan,
                                              alloc_up=s.implied_pressure > 0)

    labels = {"A": f"A. Sentiment-only ({model})", "B": f"B. Combined ({model})",
              "persistence": "Persistence (up if last change > 0)",
              "majority": f"Majority class (always {'up' if majority_up else 'down'})",
              "rule_sentiment": "Rule-based sentiment (0.6*infl + 0.4*labour)",
              "infl_signal": "Inflation sentiment agent alone (sign)",
              "unemp_signal": "Unemployment sentiment agent alone (sign)"}

    metrics, details, forecasts = [], [], []
    for key, df in strategies.items():
        df = df.copy().sort_values("quarter").reset_index(drop=True)
        df["position"] = np.where(df.alloc_up, 1, -1)
        df["ret_bp"] = df.position * df.d_be_next_bp
        m = metrics_for(df, ppy)
        m.update(cutoff_split(df, cutoff))
        # QoQ-annualised robustness target
        m["accuracy_qoq_target"] = float((df.pred_up == df.actual_up_qoq).mean())
        metrics.append({"run_id": run_id, "profile": profile, "model": model, "key": key,
                        "label": labels.get(key, key), **m})
        roll = (df.ret_bp.rolling(win).mean() / df.ret_bp.rolling(win).std(ddof=1)) * math.sqrt(ppy)
        for i, r in df.iterrows():
            details.append({"run_id": run_id, "strategy": key, "quarter": r.quarter, "alloc_up": bool(r.alloc_up),
                            "position": int(r.position), "d_breakeven_next_bp": round(float(r.d_be_next_bp), 2),
                            "strategy_return_bp": round(float(r.ret_bp), 2),
                            "cum_return_bp": round(float(df.ret_bp.iloc[: i + 1].sum()), 2),
                            "rolling_sharpe_4q": None if pd.isna(roll.iloc[i]) else round(float(roll.iloc[i]), 3)})
            forecasts.append({"quarter": r.quarter, "profile": profile, "config": key,
                              "forecast": "up" if r.pred_up else "down",
                              "prob_up": None if pd.isna(r.prob_up) else round(float(r.prob_up), 3),
                              "allocation": "inflation_hedge" if r.alloc_up else "nominal_duration",
                              "actual_up": bool(r.actual_up), "correct": bool(r.pred_up == r.actual_up)})
    # buy-and-hold long breakeven reference
    bh = base.assign(ret_bp=base.d_be_next_bp)
    metrics.append({"run_id": run_id, "profile": profile, "model": model, "key": "always_hedge",
                    "label": "Always inflation hedge (long breakeven)", "n": len(bh), "sharpe": sharpe(bh.ret_bp, ppy),
                    "mean_ret_bp": float(bh.ret_bp.mean())})
    mt = pd.DataFrame(metrics)
    mt.to_csv(outdir / "metrics.csv", index=False, lineterminator="\n", float_format="%.4f")
    pd.DataFrame(details).to_csv(outdir / "backtest_details.csv", index=False, lineterminator="\n")
    pd.DataFrame(forecasts).to_csv(outdir / "forecasts.csv", index=False, lineterminator="\n")
    write_metrics_all()

    # ---- RQ2 table and statistics
    if len(sent):
        rq2_tables(run_id, profile, base, sent, strategies, outdir, quarters)
    log.info("backtest[%s]: wrote results/%s (%d strategies)", run_id, run_id, len(strategies))
    show = mt[["key", "n", "accuracy", "balanced_acc", "binom_p", "brier", "sharpe", "acc_pre_cutoff",
               "acc_post_cutoff"]]
    print(show.round(3).to_string(index=False))


def write_metrics_all() -> None:
    """results/metrics_all.csv: one row per model across the real runs (test runs excluded).
    key = A_main, B_main, A_clean, A_big, B_big for the LLM configurations; the non-LLM baselines
    (persistence, majority, rule_sentiment, infl_signal, unemp_signal, always_hedge) come from the main run only."""
    frames = []
    for p in sorted(RESULTS.glob("*/metrics.csv")):
        if p.parent.name.endswith("_test"):
            continue
        df = pd.read_csv(p)
        prof = df["profile"].iloc[0]
        if prof != "main":
            df = df[df["key"].isin(["A", "B"])]
        df = df.assign(run_key=df["key"], key=[f"{k}_{prof}" if k in ("A", "B") else k for k in df["key"]])
        frames.append(df)
    if frames:
        allm = pd.concat(frames, ignore_index=True)
        allm = allm.drop_duplicates(subset="key", keep="last")
        allm.to_csv(RESULTS / "metrics_all.csv", index=False, lineterminator="\n", float_format="%.4f")


def _z(x: pd.Series) -> pd.Series:
    return (x - x.mean()) / x.std(ddof=1)


def rq2_tables(run_id, profile, base, sent, strategies, outdir, quarters) -> None:
    df = base.merge(sent, on="quarter")
    df["actual_dir_next"] = np.where(df.actual_up, "up", "down")
    for c in ("A", "B"):
        if c in strategies:
            s = strategies[c][["quarter", "forecast", "pred_up"]].rename(
                columns={"forecast": f"{c}_forecast", "pred_up": f"{c}_pred_up"})
            df = df.merge(s, on="quarter", how="left")
            df[f"{c}_correct"] = df[f"{c}_pred_up"] == df.actual_up
    df["infl_sentiment_up"] = df.infl_pressure > 0
    df["sign_divergence"] = df.infl_sentiment_up != df.actual_up
    df["z_infl_pressure"] = _z(df.infl_pressure)
    df["z_d_pi_next"] = _z(df.d_pi_next)
    df["magnitude_divergence"] = (df.z_infl_pressure - df.z_d_pi_next).abs()
    df["divergence_rank"] = df.magnitude_divergence.rank(ascending=False, method="first").astype(int)
    df["actual_next"] = df["actual_dir_next"]            # names expected by scripts/export_to_overleaf.py
    df["divergence"] = df["magnitude_divergence"]
    cols = ["quarter", "pi_yoy", "d_pi", "pi_next", "d_pi_next", "actual_next", "infl_pressure", "labour_tight",
            "implied_pressure", "infl_direction", "A_forecast", "B_forecast", "A_correct", "B_correct",
            "sign_divergence", "z_infl_pressure", "z_d_pi_next", "divergence", "divergence_rank"]
    df[[c for c in cols if c in df.columns]].to_csv(outdir / "rq2_table.csv", index=False, lineterminator="\n",
                                                    float_format="%.3f")

    # correlations: does news LEAD the data (d_pi_next) or REACT to it (d_pi, pi level)?
    lex = PROCESSED / "lexicon_scores.csv"
    tests = [("infl_pressure", "d_pi_next", "news -> next change (forecasting)"),
             ("infl_pressure", "d_pi", "news vs change just printed (reaction)"),
             ("infl_pressure", "pi_yoy", "news vs inflation LEVEL"),
             ("labour_tight", "d_pi_next", "labour tightness -> next change"),
             ("implied_pressure", "d_pi_next", "unemployment-implied pressure -> next change"),
             ("labour_tight", "unrate_avg", "labour tightness vs unemployment level (should be negative)"),
             ("labour_tight", "d_unrate", "labour tightness vs change in unemployment (should be negative)")]
    if lex.exists():
        ls = pd.read_csv(lex)
        for ag, col in (("inflation", "vader_mean"), ("inflation", "finbert_mean")):
            if col in ls.columns:
                t = ls[ls.agent == ag][["quarter", col]].rename(columns={col: f"lex_{col}"})
                df = df.merge(t, on="quarter", how="left")
                tests += [(f"lex_{col}", "d_pi_next", f"{col} tone -> next change"),
                          (f"lex_{col}", "infl_pressure", f"{col} tone vs LLM inflation pressure")]
    rows = []
    for x, y, desc in tests:
        d = df[[x, y]].dropna()
        if len(d) >= 4 and d[x].std() > 0 and d[y].std() > 0:
            pr, pp = stats.pearsonr(d[x], d[y])
            sr, sp = stats.spearmanr(d[x], d[y])
        else:
            pr = pp = sr = sp = np.nan
        rows.append({"x": x, "y": y, "description": desc, "n": len(d), "pearson_r": pr, "pearson_p": pp,
                     "spearman_rho": sr, "spearman_p": sp})
    pd.DataFrame(rows).to_csv(outdir / "rq2_stats.csv", index=False, lineterminator="\n", float_format="%.3f")
    df.to_csv(outdir / "sentiment_signals.csv", index=False, lineterminator="\n", float_format="%.4f")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--profile", default="main")
    ap.add_argument("--quarters", default=None)
    a = ap.parse_args(argv)
    load_env()
    setup_logging(a.run_id)
    backtest(a.run_id, a.profile, study_quarters(a.quarters))


if __name__ == "__main__":
    main()
