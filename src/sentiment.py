"""Sentiment classification for all three pipelines with a shared output contract.

Output per pipeline: DataFrame[feedback_id, sentiment_label, confidence, status]
status in {"ok", "missing", "invalid", "failed"}. Failed rows keep sentiment_label = None and
are never silently dropped: evaluation counts them as incorrect and reports them.
"""
from __future__ import annotations

import html
from typing import Callable

import pandas as pd

from src.config import PROMPT_DIR, SENTIMENT_LABELS
from src.models.llm_base import SENTIMENT_SCHEMA, BudgetExceeded, UsageLedger

SENTIMENT_PROMPT = (PROMPT_DIR / "sentiment.md").read_text(encoding="utf-8")


def escape_review(text: str, max_chars: int | None = None) -> str:
    """Neutralize tag-like content so a review cannot close its own <review> wrapper."""
    t = text if max_chars is None or len(text) <= max_chars else text[:max_chars] + " [...]"
    return html.escape(t, quote=False)


def format_batch(texts: list[str], max_chars: int | None = 1500) -> tuple[str, list[str]]:
    keys = [f"r{i + 1}" for i in range(len(texts))]
    body = "\n".join(f'<review id="{k}">{escape_review(t, max_chars)}</review>' for k, t in zip(keys, texts))
    return body, keys


def validate_sentiment_output(data: dict | None, keys: list[str]) -> tuple[dict[str, str], int]:
    """Return {key: label} for valid entries plus count of invalid/unknown entries."""
    out: dict[str, str] = {}
    invalid = 0
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        return out, len(keys)
    valid_keys = set(keys)
    for item in data["results"]:
        if not isinstance(item, dict):
            invalid += 1
            continue
        k = str(item.get("id", "")).strip()
        lab = str(item.get("sentiment_label", "")).strip().lower()
        if k in valid_keys and lab in SENTIMENT_LABELS and k not in out:
            out[k] = lab
        else:
            invalid += 1
    return out, invalid


def classify_llm(llm, df: pd.DataFrame, batch_size: int = 20, ledger: UsageLedger | None = None,
                 log: Callable[[str], None] = lambda s: None, cost_fn=None) -> pd.DataFrame:
    ledger = ledger or UsageLedger()
    ids = df["feedback_id"].tolist()
    texts = df["cleaned_feedback_text"].tolist()
    labels: dict[str, str] = {}
    status: dict[str, str] = {}

    def run(batch_ids, batch_texts):
        body, keys = format_batch(batch_texts)
        user = f"Classify these {len(keys)} reviews.\n\n{body}"
        res = llm.complete_json(SENTIMENT_PROMPT, user, SENTIMENT_SCHEMA, max_tokens=60 * len(keys) + 200)
        ledger.add(res, cost_fn(res) if cost_fn else 0.0)
        got, invalid = validate_sentiment_output(res.data, keys)
        ledger.invalid_outputs += invalid if res.data is not None else 0
        for k, fid in zip(keys, batch_ids):
            if k in got:
                labels[fid] = got[k]
                status[fid] = "ok"
        return [(fid, t) for k, fid, t in zip(keys, batch_ids, batch_texts) if k not in got], res

    budget_hit = False
    for start in range(0, len(ids), batch_size):
        b_ids, b_txt = ids[start:start + batch_size], texts[start:start + batch_size]
        try:
            missing, res = run(b_ids, b_txt)
            if missing:  # one bounded retry for ids the model skipped or mangled
                ledger.retries += 1
                missing2, _ = run([m[0] for m in missing], [m[1] for m in missing])
                for fid, _t in missing2:
                    status[fid] = "failed" if res.data is None else "missing"
        except BudgetExceeded as exc:
            log(str(exc))
            budget_hit = True
            for fid in ids[start:]:
                status.setdefault(fid, "not_run_budget")
            break
        log(f"sentiment {min(start + batch_size, len(ids))}/{len(ids)}")
    out = pd.DataFrame({"feedback_id": ids})
    out["sentiment_label"] = out["feedback_id"].map(labels)
    out["confidence"] = None
    out["status"] = out["feedback_id"].map(status).fillna("failed")
    out.attrs["budget_hit"] = budget_hit
    return out


def classify_specialized(classifier, df: pd.DataFrame) -> pd.DataFrame:
    labels, confs, scores = classifier.predict(df["cleaned_feedback_text"].tolist())
    return pd.DataFrame({"feedback_id": df["feedback_id"].tolist(), "sentiment_label": labels,
                         "confidence": confs, "status": "ok"})
