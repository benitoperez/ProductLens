"""Public app review collection.

Primary source: Google Play public review listings via the maintained open-source
`google-play-scraper` package (no login, no CAPTCHA bypass, conservative request rate).

Investigated alternative: the Apple App Store customer-review RSS feed
(itunes.apple.com/{cc}/rss/customerreviews/...). On 2026-12-03 it returned HTTP 200 with
zero review entries for all three apps, so it could not supply data. It is kept here as an
optional collector so the methodology can be re-checked later.

Reviewer names and avatars are never stored.
"""
from __future__ import annotations

import re
import time
from datetime import datetime, timezone
from typing import Callable

import httpx
import numpy as np
import pandas as pd

from src.config import APPS, AppSpec, RANDOM_SEED
from src.data_processing import normalize_records

_PLAY_URL = re.compile(r"play\.google\.com/store/apps/details\?(?:.*&)?id=([\w.]+)")
_PLAY_ID = re.compile(r"^[a-zA-Z][\w]*(\.[\w]+)+$")
_APPLE_URL = re.compile(r"apps\.apple\.com/.*/id(\d+)")


def parse_google_play_id(value: str) -> str:
    """Accept a package id or a Play Store URL; return the package id."""
    value = (value or "").strip()
    m = _PLAY_URL.search(value)
    if m:
        return m.group(1)
    if _PLAY_ID.match(value):
        return value
    raise ValueError(f"Not a Google Play package id or URL: {value!r}")


def parse_app_store_id(value: str) -> str:
    value = (value or "").strip()
    m = _APPLE_URL.search(value)
    if m:
        return m.group(1)
    if value.isdigit():
        return value
    if value.lower().startswith("id") and value[2:].isdigit():
        return value[2:]
    raise ValueError(f"Not an App Store id or URL: {value!r}")


def google_play_url(package: str) -> str:
    return f"https://play.google.com/store/apps/details?id={package}&hl=en_US&gl=US"


def normalize_google_play(raw: list[dict], spec: AppSpec, collected_at: str) -> list[dict]:
    out = []
    for r in raw:
        at = r.get("at")
        out.append({
            "product_id": spec.product_id, "product_name": spec.product_name,
            "product_category": spec.product_category, "source": "google_play",
            "source_url": google_play_url(spec.google_play_id),
            "original_review_id": r.get("reviewId", ""), "review_title": "",
            "original_feedback_text": r.get("content") or "", "star_rating": r.get("score"),
            "review_date": at.isoformat() if hasattr(at, "isoformat") else at,
            "collected_at": collected_at, "language": "en", "is_synthetic": False,
        })
    return out


def normalize_app_store_rss(payload: dict, spec: AppSpec, collected_at: str) -> list[dict]:
    entries = (payload.get("feed") or {}).get("entry") or []
    if isinstance(entries, dict):
        entries = [entries]
    out = []
    for e in entries:
        if "im:rating" not in e:  # first entry can be app metadata
            continue
        out.append({
            "product_id": spec.product_id, "product_name": spec.product_name,
            "product_category": spec.product_category, "source": "apple_app_store",
            "source_url": f"https://apps.apple.com/us/app/id{spec.app_store_id}",
            "original_review_id": e.get("id", {}).get("label", ""),
            "review_title": e.get("title", {}).get("label", ""),
            "original_feedback_text": e.get("content", {}).get("label", ""),
            "star_rating": e.get("im:rating", {}).get("label"),
            "review_date": e.get("updated", {}).get("label"), "collected_at": collected_at,
            "language": "en", "is_synthetic": False,
        })
    return out


def fetch_app_store_rss(spec: AppSpec, pages: int = 10, timeout: float = 20.0) -> list[dict]:
    collected_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out: list[dict] = []
    with httpx.Client(timeout=timeout) as client:
        for page in range(1, pages + 1):
            url = f"https://itunes.apple.com/us/rss/customerreviews/page={page}/id={spec.app_store_id}/sortby=mostrecent/json"
            try:
                resp = client.get(url)
                resp.raise_for_status()
                batch = normalize_app_store_rss(resp.json(), spec, collected_at)
            except Exception:
                break
            if not batch:
                break
            out.extend(batch)
            time.sleep(1.0)
    return out


def fetch_google_play(spec: AppSpec, pool_size: int = 1500, page_size: int = 200, max_retries: int = 3,
                      sleep_s: float = 1.5, log: Callable[[str], None] = print) -> list[dict]:
    """Fetch the newest public English/US reviews, page by page, with bounded retries."""
    from google_play_scraper import Sort, reviews

    collected_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    raw: list[dict] = []
    token = None
    while len(raw) < pool_size:
        for attempt in range(1, max_retries + 1):
            try:
                batch, token = reviews(spec.google_play_id, lang="en", country="us", sort=Sort.NEWEST,
                                       count=min(page_size, pool_size - len(raw)), continuation_token=token)
                break
            except Exception as exc:  # network / parsing failure
                log(f"  {spec.product_name}: attempt {attempt} failed: {exc}")
                if attempt == max_retries:
                    return normalize_google_play(raw, spec, collected_at)
                time.sleep(sleep_s * 2 ** attempt)
        if not batch:
            break
        raw.extend(batch)
        log(f"  {spec.product_name}: {len(raw)} raw reviews fetched")
        if token is None or getattr(token, "token", None) is None:
            break
        time.sleep(sleep_s)
    return normalize_google_play(raw, spec, collected_at)


def select_sample(df: pd.DataFrame, target: int, min_words: int = 4, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Seeded simple random sample of substantive reviews from the newest-review pool.

    Reviews under `min_words` words ("good", "nice app") carry almost no theme information,
    so they are excluded. This is disclosed as a selection rule in the report. Ratings are
    NOT used for selection, so the natural rating mix of recent reviews is preserved.
    """
    words = df["cleaned_feedback_text"].str.split().str.len()
    eligible = df[words >= min_words]
    if len(eligible) <= target:
        return eligible.reset_index(drop=True)
    return eligible.sample(n=target, random_state=seed).reset_index(drop=True)


def collect_all(apps: tuple[AppSpec, ...] = APPS, pool_size: int = 1500, log: Callable[[str], None] = print,
                ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Returns (raw_pool_df, experiment_df, methodology_summary)."""
    pools, samples, summary = [], [], {"apps": {}}
    for spec in apps:
        log(f"Collecting {spec.product_name} ({spec.google_play_id})")
        recs = fetch_google_play(spec, pool_size=pool_size, log=log)
        pool = normalize_records(recs)
        sample = select_sample(pool, spec.target_reviews)
        pools.append(pool)
        samples.append(sample)
        dates = pd.to_datetime(sample["review_date"], errors="coerce", utc=True)
        summary["apps"][spec.product_id] = {
            "product_name": spec.product_name, "google_play_id": spec.google_play_id,
            "raw_fetched": len(recs), "after_cleaning": len(pool), "selected": len(sample),
            "target": spec.target_reviews,
            "date_min": None if dates.isna().all() else dates.min().isoformat(),
            "date_max": None if dates.isna().all() else dates.max().isoformat(),
            "rating_counts": {str(k): int(v) for k, v in sample["star_rating"].value_counts().sort_index().items()},
        }
    summary["source"] = "Google Play public review listings (google-play-scraper), lang=en, country=us, sort=NEWEST"
    summary["selection"] = ("Newest-review pool per app, cleaned and deduplicated; reviews with >= 4 words; "
                            f"seeded simple random sample (seed={RANDOM_SEED}) of up to target size.")
    return pd.concat(pools, ignore_index=True), pd.concat(samples, ignore_index=True), summary


def rating_mix(df: pd.DataFrame) -> dict:
    return {str(k): int(v) for k, v in df["star_rating"].value_counts(dropna=False).sort_index().items()}


__all__ = ["parse_google_play_id", "parse_app_store_id", "normalize_google_play", "normalize_app_store_rss",
           "fetch_google_play", "fetch_app_store_rss", "select_sample", "collect_all", "rating_mix", "np"]
