"""Stage: the two essay figures, generated from results/ files only.
Figure 1: YoY CPI inflation vs sentiment scores, wrong quarters of configuration A shaded.
Figure 2: accuracy of A, B and baselines (left) and stylised Sharpe (right)."""
from __future__ import annotations

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import PROCESSED, RESULTS, get_logger, load_env, setup_logging


def make_figures(run_id: str, clean_run_id: str = "clean_1") -> None:
    log = get_logger()
    d = RESULTS / run_id
    figdir = d / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    q = pd.read_csv(PROCESSED / "quarterly.csv", index_col=0)
    rq2 = pd.read_csv(d / "rq2_table.csv")
    fc = pd.read_csv(d / "forecasts.csv")
    mt = pd.read_csv(d / "metrics.csv")

    # ---------------- Figure 1
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(rq2))
    ax.plot(x, rq2.pi_yoy, color="black", lw=2.2, marker="o", label="US CPI inflation, YoY % (left)")
    ax.set_ylabel("CPI inflation, YoY %")
    ax.set_xticks(x)
    ax.set_xticklabels(rq2.quarter, rotation=60, fontsize=8)
    a = fc[fc.config == "A"].set_index("quarter")
    for i, qu in enumerate(rq2.quarter):
        if qu in a.index and not a.loc[qu, "correct"]:
            ax.axvspan(i - 0.5, i + 0.5, color="red", alpha=0.12, lw=0)
    ax2 = ax.twinx()
    ax2.plot(x, rq2.infl_pressure, color="tab:blue", ls="--", marker="s", ms=4, label="Inflation-sentiment score (right)")
    ax2.plot(x, rq2.labour_tight, color="tab:green", ls=":", marker="^", ms=4, label="Labour-tightness score (right)")
    ax2.axhline(0, color="grey", lw=0.6)
    ax2.set_ylim(-1.05, 1.05)
    ax2.set_ylabel("Agent score (-1 easing/loosening ... +1 rising/tightening)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    h1.append(plt.Rectangle((0, 0), 1, 1, color="red", alpha=0.12))
    l1.append("Config A wrong")
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(figdir / "fig_sentiment_vs_cpi.png", dpi=200)
    plt.close(fig)

    # ---------------- Figure 2
    rows = [(k, l) for k, l in [("A", "A. Sentiment-only"), ("B", "B. Combined"), ("persistence", "Persistence"),
                                ("majority", "Majority class"), ("infl_signal", "Infl. signal alone")]]
    sel = []
    for k, l in rows:
        r = mt[mt.key == k]
        if len(r):
            sel.append((l, float(r.accuracy.iloc[0]), float(r.sharpe.iloc[0]), int(r.n.iloc[0]), float(r.binom_p.iloc[0])))
    cr = RESULTS / clean_run_id / "metrics.csv"
    if cr.exists():
        c = pd.read_csv(cr)
        c = c[c.key == "A"]
        if len(c):
            sel.insert(2, ("A. Llama 2 (clean)", float(c.accuracy.iloc[0]), float(c.sharpe.iloc[0]), int(c.n.iloc[0]),
                           float(c.binom_p.iloc[0])))
    fig, (axa, axs) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1.3, 1]})
    names = [s[0] for s in sel]
    cols = ["tab:blue", "tab:orange", "tab:purple", "grey", "grey", "grey"][: len(sel)]
    axa.bar(names, [s[1] for s in sel], color=cols)
    axa.axhline(0.5, color="red", ls="--", lw=1)
    axa.text(len(sel) - 0.5, 0.51, "coin flip", color="red", fontsize=7, ha="right")
    for i, s in enumerate(sel):
        axa.text(i, s[1] + 0.01, f"{s[1]:.0%}\n(p={s[4]:.2f})", ha="center", fontsize=7)
    axa.set_ylim(0, 1.1)
    axa.set_ylabel(f"Directional accuracy (n={sel[0][3]})")
    axa.tick_params(axis="x", rotation=30, labelsize=7)
    axa.set_title("Accuracy", fontsize=9)
    axs.bar(names, [s[2] for s in sel], color=cols)
    axs.axhline(0, color="black", lw=0.6)
    axs.set_ylabel("Stylised Sharpe (annualised)")
    axs.tick_params(axis="x", rotation=30, labelsize=7)
    axs.set_title("Breakeven-trade Sharpe (proxy, no costs)", fontsize=9)
    fig.tight_layout()
    fig.savefig(figdir / "fig_accuracy_sharpe.png", dpi=200)
    plt.close(fig)
    log.info("figures[%s]: wrote %s", run_id, figdir)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args(argv)
    load_env()
    setup_logging(a.run_id)
    make_figures(a.run_id)


if __name__ == "__main__":
    main()
