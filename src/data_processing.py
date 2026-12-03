"""Normalization, cleaning, deduplication, column detection, and synthetic demo data.

Cleaning is deliberately light: we keep punctuation, casing, negation and emoji because
those carry sentiment signal. We only strip whitespace noise and obvious personal data.
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd

SCHEMA = [
    "feedback_id", "product_id", "product_name", "product_category", "source", "source_url",
    "original_review_id", "review_title", "original_feedback_text", "cleaned_feedback_text",
    "star_rating", "review_date", "collected_at", "language", "is_synthetic",
]

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)")
_URL = re.compile(r"https?://\S+")
_WS = re.compile(r"\s+")


def clean_text(text: object) -> str:
    """Remove PII-like tokens and normalize whitespace; keep everything else."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = str(text)
    s = _EMAIL.sub("[email]", s)
    s = _URL.sub("[link]", s)
    s = _PHONE.sub("[phone]", s)
    s = _WS.sub(" ", s).strip()
    return s


def make_feedback_id(product_id: str, source: str, original_id: str, text: str) -> str:
    key = f"{product_id}|{source}|{original_id or ''}|{text[:200]}"
    return f"{product_id[:3]}-" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]


def normalize_records(records: list[dict]) -> pd.DataFrame:
    """Coerce arbitrary source dicts into the normalized schema."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for r in records:
        original = r.get("original_feedback_text") or r.get("text") or ""
        cleaned = clean_text(original)
        rating = r.get("star_rating")
        try:
            rating = int(rating) if rating not in (None, "") and not pd.isna(rating) else None
            if rating is not None and not 1 <= rating <= 5:
                rating = None
        except (TypeError, ValueError):
            rating = None
        date = pd.to_datetime(r.get("review_date"), errors="coerce", utc=True)
        row = {
            "product_id": r.get("product_id", "uploaded"),
            "product_name": r.get("product_name", "Uploaded product"),
            "product_category": r.get("product_category", "Unspecified"),
            "source": r.get("source", "unknown"),
            "source_url": r.get("source_url", ""),
            "original_review_id": str(r.get("original_review_id") or ""),
            "review_title": clean_text(r.get("review_title") or ""),
            "original_feedback_text": str(original),
            "cleaned_feedback_text": cleaned,
            "star_rating": rating,
            "review_date": None if pd.isna(date) else date.isoformat(),
            "collected_at": r.get("collected_at", now),
            "language": r.get("language", "en"),
            "is_synthetic": bool(r.get("is_synthetic", False)),
        }
        row["feedback_id"] = r.get("feedback_id") or make_feedback_id(
            row["product_id"], row["source"], row["original_review_id"], cleaned)
        rows.append(row)
    df = pd.DataFrame(rows, columns=SCHEMA)
    return clean_dataframe(df)


def clean_dataframe(df: pd.DataFrame, min_chars: int = 3) -> pd.DataFrame:
    """Drop blanks, too-short records and duplicates (by source id, then by text)."""
    if df.empty:
        return df.reindex(columns=SCHEMA)
    df = df.copy()
    df["cleaned_feedback_text"] = df["cleaned_feedback_text"].fillna("").astype(str)
    df = df[df["cleaned_feedback_text"].str.len() >= min_chars]
    has_id = df["original_review_id"].astype(str).str.len() > 0
    df = pd.concat([
        df[has_id].drop_duplicates(subset=["product_id", "source", "original_review_id"]),
        df[~has_id],
    ])
    df["_norm"] = df["cleaned_feedback_text"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    df = df.drop_duplicates(subset=["product_id", "_norm"]).drop(columns="_norm")
    df = df.drop_duplicates(subset=["feedback_id"])
    return df.reset_index(drop=True)


# ---- CSV column detection --------------------------------------------------------
_TEXT_HINTS = ("review", "feedback", "comment", "text", "content", "body", "message", "response", "verbatim")
_RATING_HINTS = ("rating", "stars", "score", "star")
_DATE_HINTS = ("date", "time", "created", "submitted", "at")
_TITLE_HINTS = ("title", "subject", "headline")
_ID_HINTS = ("id", "review_id", "uuid")


def detect_columns(df: pd.DataFrame) -> dict[str, str | None]:
    """Heuristically map uploaded CSV columns to schema fields."""
    cols = list(df.columns)
    lower = {c: str(c).lower() for c in cols}

    def pick(hints, predicate=None, exclude=()):
        scored = []
        for c in cols:
            if c in exclude:
                continue
            name = lower[c]
            score = sum(2 if name == h else 1 for h in hints if h in name)
            if predicate is not None and score == 0:
                try:
                    score = 0.5 if predicate(df[c]) else 0
                except Exception:
                    score = 0
            if score:
                scored.append((score, c))
        return max(scored)[1] if scored else None

    def is_long_text(s: pd.Series) -> bool:
        s = s.dropna().astype(str)
        return len(s) > 0 and s.str.len().mean() > 30

    text_candidates = [c for c in cols if any(h in lower[c] for h in _TEXT_HINTS)]
    text_col = None
    if text_candidates:
        text_col = max(text_candidates, key=lambda c: df[c].dropna().astype(str).str.len().mean() or 0)
    if text_col is None:
        longs = [c for c in cols if df[c].dtype == object and is_long_text(df[c])]
        text_col = max(longs, key=lambda c: df[c].dropna().astype(str).str.len().mean()) if longs else None

    def numeric_1_5(s):
        v = pd.to_numeric(s, errors="coerce").dropna()
        return len(v) > 0 and v.between(1, 5).mean() > 0.9

    rating_col = pick(_RATING_HINTS, numeric_1_5, exclude=(text_col,))
    date_col = pick(_DATE_HINTS, None, exclude=(text_col, rating_col))
    title_col = pick(_TITLE_HINTS, None, exclude=(text_col, rating_col, date_col))
    id_col = pick(_ID_HINTS, None, exclude=(text_col, rating_col, date_col, title_col))
    return {"text": text_col, "rating": rating_col, "date": date_col, "title": title_col, "id": id_col}


def from_uploaded_csv(df: pd.DataFrame, mapping: dict[str, str | None], product_name: str,
                      product_category: str = "Unspecified", source: str = "uploaded_csv") -> pd.DataFrame:
    if not mapping.get("text"):
        raise ValueError("A feedback text column is required.")
    pid = re.sub(r"\W+", "_", product_name.strip().lower()) or "uploaded"
    recs = []
    for _, row in df.iterrows():
        recs.append({
            "product_id": pid, "product_name": product_name, "product_category": product_category,
            "source": source, "source_url": "",
            "original_review_id": row[mapping["id"]] if mapping.get("id") else "",
            "review_title": row[mapping["title"]] if mapping.get("title") else "",
            "original_feedback_text": row[mapping["text"]],
            "star_rating": row[mapping["rating"]] if mapping.get("rating") else None,
            "review_date": row[mapping["date"]] if mapping.get("date") else None,
        })
    return normalize_records(recs)


# ---- Synthetic demonstration data (NEVER experimental data) -----------------------
_SYN = {
    "positive": ["Love how fast logging meals is now.", "Great update, the new widgets are super handy!",
                 "Support fixed my issue within a day, thank you.", "Clean design and very easy to use."],
    "neutral": ["I use it mostly on weekends.", "The app changed its layout this week.",
                "Would be nice to export my data to CSV.", "It works okay, nothing special either way."],
    "negative": ["Crashes every time I open the camera.", "Subscription price doubled with no new features.",
                 "Can't log in since the update, keeps saying session expired.",
                 "Too many ads, it's unusable now.", "Sync is broken and I lost a week of data."],
}


def synthetic_dataset(n: int = 60, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    recs = []
    base = pd.Timestamp("2026-11-01", tz="UTC")
    for i in range(n):
        label = rng.choice(["positive", "neutral", "negative"], p=[0.3, 0.2, 0.5])
        text = rng.choice(_SYN[label])
        star = {"positive": rng.integers(4, 6), "neutral": 3, "negative": rng.integers(1, 3)}[label]
        recs.append({
            "product_id": "demo_app", "product_name": "Demo App (synthetic)", "product_category": "Synthetic demo",
            "source": "synthetic", "original_review_id": f"syn-{i}",
            "original_feedback_text": f"{text} (demo #{i})", "star_rating": int(star),
            "review_date": (base + pd.Timedelta(days=int(rng.integers(0, 30)))).isoformat(),
            "is_synthetic": True,
        })
    return normalize_records(recs)
