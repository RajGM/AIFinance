"""Runs every stage in order; a stage whose outputs are already complete is skipped.

  python run_all.py --profile main --run-id main_1
  python run_all.py --profile clean --run-id clean_1
  python run_all.py --profile main --quarters 2023Q1,2025Q2 --run-id main_test
  python run_all.py --profile main --stage backtest            # one stage only
Flags: --refresh (ignore caches for the selected stage), --dry-run (build + save prompts, no LLM calls)."""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from common import get_logger, load_config, load_env, set_overrides, setup_logging, study_quarters  # noqa: E402

STAGES = ["fetch_fred", "fetch_guardian", "build_inputs", "leakage_probe", "run_sentiment", "run_fundamentals",
          "lexicon", "backtest", "figures"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="main", choices=["main", "clean", "big"])
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--quarters", default=None, help="comma list, e.g. 2023Q1,2025Q2 (testing subset)")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--stage", default=None, choices=STAGES)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args(argv)

    load_env()
    set_overrides(seed=a.seed)
    cfg = load_config()
    run_id = a.run_id or f"{a.profile}_{datetime.now():%Y%m%d}"
    log = setup_logging(run_id)
    quarters = study_quarters(a.quarters)
    all_quarters = study_quarters()
    log.info("run_id=%s profile=%s quarters=%d%s", run_id, a.profile, len(quarters), " DRY-RUN" if a.dry_run else "")

    from agents import Ctx
    ctx = Ctx(profile=a.profile, run_id=run_id, refresh=a.refresh, dry_run=a.dry_run)
    stages = [a.stage] if a.stage else STAGES
    counts = {}
    t0 = time.time()
    try:
        import workflow
        if "run_sentiment" in stages or "run_fundamentals" in stages or "leakage_probe" in stages:
            if not a.dry_run:
                workflow.start_manifest(ctx)
        for st in stages:
            log.info("=== stage %s ===", st)
            if st == "fetch_fred":
                import fetch_fred
                r = fetch_fred.fetch_fred(a.refresh and a.stage == st)
                fetch_fred.build_quarterly()
                fetch_fred.check_target_rows()
                log.info("%s %s", "SKIP" if r["fetched"] == 0 else "DONE", r)
            elif st == "fetch_guardian":
                import fetch_guardian
                r = fetch_guardian.fetch_guardian(all_quarters, a.refresh and a.stage == st)
                log.info("%s %s", "SKIP" if r["fetched"] == 0 else "DONE", r)
            elif st == "build_inputs":
                import build_inputs
                build_inputs.build_inputs(a.profile, all_quarters)  # cheap and deterministic: always rebuilt
                log.info("DONE (rebuilt deterministically)")
            elif st == "leakage_probe":
                import leakage_probe
                if a.dry_run:
                    log.info("SKIP (dry run)")
                else:
                    leakage_probe.leakage_probe(ctx, a.refresh and a.stage == st)
            elif st == "run_sentiment":
                r = workflow.run_sentiment(ctx, quarters)
                log.info("%s %s", "SKIP" if r["done"] == 0 and r["failed"] == 0 else "DONE", r)
            elif st == "run_fundamentals":
                r = workflow.run_fundamentals(ctx, quarters)
                log.info("%s %s", "SKIP" if r["done"] == 0 and r["failed"] == 0 else "DONE", r)
            elif st == "lexicon":
                import lexicon_score
                lexicon_score.run()
            elif st == "backtest":
                if a.dry_run:
                    continue
                import backtest
                backtest.backtest(run_id, a.profile, quarters)
            elif st == "figures":
                if a.dry_run:
                    continue
                import figures
                figures.make_figures(run_id)
    except KeyboardInterrupt:
        log.warning("Interrupted (Ctrl+C). Finished files are kept; re-run to resume.")
        counts = workflow.summary(ctx, quarters)
        workflow.finish_manifest(ctx, counts)
        return 130
    except Exception:
        log.exception("stage failed")
        raise
    if not a.dry_run:
        counts = workflow.summary(ctx, quarters)
        if "run_sentiment" in stages or "run_fundamentals" in stages:
            workflow.finish_manifest(ctx, counts)
    log.info("finished in %.0fs", time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
