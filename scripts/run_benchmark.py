"""Reproducible benchmark entry point.

Examples:
    python scripts/run_benchmark.py --mode quick                      # 30-review smoke test, 1 trial
    python scripts/run_benchmark.py --mode full --pipelines A B       # local pipelines only
    python scripts/run_benchmark.py --mode full --pipelines C --authorize-hosted --spend-limit 5
    python scripts/run_benchmark.py --estimate                        # print hosted cost estimate only

Hosted (Claude) calls require BOTH an ANTHROPIC_API_KEY and the explicit --authorize-hosted flag,
which confirms you accept sending review text to Anthropic.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C  # noqa: E402
from src.benchmarking import estimate_hosted_cost, load_dataset, run_benchmark  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["quick", "full"], default="quick")
    ap.add_argument("--pipelines", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    ap.add_argument("--sizes", nargs="+", type=int, help="override sample sizes")
    ap.add_argument("--trials", type=int, help="override number of repeated trials")
    ap.add_argument("--spend-limit", type=float, default=None, help="hosted spend guardrail in USD")
    ap.add_argument("--authorize-hosted", action="store_true", help="allow sending reviews to Anthropic")
    ap.add_argument("--estimate", action="store_true", help="only print the hosted cost estimate")
    args = ap.parse_args()

    base = C.QUICK_CONFIG if args.mode == "quick" else C.FULL_CONFIG
    cfg = dataclasses.replace(base, pipelines=tuple(args.pipelines),
                              sample_sizes=tuple(args.sizes) if args.sizes else base.sample_sizes,
                              trials=args.trials or base.trials,
                              spend_limit_usd=args.spend_limit if args.spend_limit is not None else base.spend_limit_usd)
    df = load_dataset()
    restrict = None
    if args.mode == "quick" and C.HUMAN_SAMPLE.exists():
        # quick mode runs on the frozen 30-review human-evaluation sample
        import pandas as pd

        restrict = pd.read_csv(C.HUMAN_SAMPLE, dtype={"feedback_id": str})["feedback_id"].tolist()
        df = df[df["feedback_id"].isin(restrict)]
    est = estimate_hosted_cost(df, cfg.sample_sizes, cfg.trials)
    print("Hosted cost estimate (Claude, pre-run, from character counts):")
    print(json.dumps(est, indent=2))
    if args.estimate:
        return
    if "C" in cfg.pipelines and est["estimated_total_usd"] > cfg.spend_limit_usd:
        print(f"NOTE: estimate ${est['estimated_total_usd']:.2f} exceeds limit ${cfg.spend_limit_usd:.2f}; "
              "Claude runs will stop when the guard trips and remaining trials are reported as uncompleted.")
    # The stored analytical result ("primary") is always trial 1 at the largest configured size
    # (900 in full mode), even when sizes are run in separate invocations.
    primary = max(base.sample_sizes) if args.mode == "full" else None
    summary = run_benchmark(cfg, df=df, api_key=os.getenv("ANTHROPIC_API_KEY"),
                            authorize_hosted=args.authorize_hosted, primary_size=primary,
                            dataset_identifier=f"experiment_dataset:{args.mode}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
