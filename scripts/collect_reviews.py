"""Collect public reviews for Cal AI, Snapchat and ESPN Fantasy and freeze the experiment dataset.

Usage:
    python scripts/collect_reviews.py            # collect if no dataset exists
    python scripts/collect_reviews.py --refresh  # re-collect (overwrites the frozen dataset!)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as C  # noqa: E402
from src.labeling import ensure_sample  # noqa: E402
from src.sources.app_reviews import collect_all  # noqa: E402
from src.storage import dataset_hash, write_csv, write_json  # noqa: E402
from src.benchmarking import now_iso  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-collect even if a dataset exists")
    ap.add_argument("--pool", type=int, default=1500, help="newest reviews to fetch per app before sampling")
    args = ap.parse_args()
    if C.EXPERIMENT_DATASET.exists() and not args.refresh:
        print(f"Dataset already exists at {C.EXPERIMENT_DATASET}. Use --refresh to re-collect.")
        return
    if args.refresh and C.HUMAN_LABELS.exists():
        print("WARNING: human labels exist and refer to the previous dataset; they are kept but may not match.")
    pool, sample, summary = collect_all(pool_size=args.pool)
    stamp = now_iso().replace(":", "")
    write_csv(C.RAW_DIR / f"google_play_pool_{stamp}.csv", pool)
    write_csv(C.EXPERIMENT_DATASET, sample)
    summary.update({"collected_at": now_iso(), "n_total": int(len(sample)), "dataset_hash": dataset_hash(sample),
                    "raw_pool_file": f"data/raw/google_play_pool_{stamp}.csv",
                    "apple_app_store_rss_status": "Checked 2026-12-03: HTTP 200 but zero review entries for all "
                                                  "three apps; not usable as a source."})
    write_json(C.EXPERIMENT_MANIFEST, summary)
    if not C.HUMAN_SAMPLE.exists():
        ensure_sample(sample)
    for app, s in summary["apps"].items():
        print(f"{s['product_name']}: fetched {s['raw_fetched']}, cleaned {s['after_cleaning']}, selected "
              f"{s['selected']}/{s['target']}  dates {s['date_min']} -> {s['date_max']}  ratings {s['rating_counts']}")
    print(f"Total: {len(sample)} reviews; dataset hash {summary['dataset_hash']}")


if __name__ == "__main__":
    main()
