"""Independent human reference labels (single annotator, 30 reviews).

The sample is drawn once (seeded, stratified by app and star-rating band) and frozen in
data/evaluation/human_label_sample.csv. Labels are saved after every click to
data/evaluation/human_labels.json so labeling can be resumed. Nothing here ever creates,
infers or augments a label: only `save_label` writes, and only with a user-chosen value.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from src import config as C
from src.statistics import stratified_sample
from src.storage import read_csv, read_json, write_csv, write_json


def ensure_sample(df: pd.DataFrame, per_app: int = 10, seed: int = C.RANDOM_SEED) -> pd.DataFrame:
    if C.HUMAN_SAMPLE.exists():
        return read_csv(C.HUMAN_SAMPLE)
    sample, report = stratified_sample(df, per_app=per_app, seed=seed)
    cols = ["feedback_id", "product_id", "product_name", "cleaned_feedback_text", "star_rating"]
    write_csv(C.HUMAN_SAMPLE, sample[cols])
    write_json(C.EVAL_DIR / "human_sample_report.json", report)
    return sample[cols]


def load_labels() -> dict[str, dict]:
    return read_json(C.HUMAN_LABELS, default={}) or {}


def save_label(feedback_id: str, label: str) -> None:
    if label not in C.SENTIMENT_LABELS:
        raise ValueError(label)
    labels = load_labels()
    labels[str(feedback_id)] = {"label": label, "labeled_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                "annotator": "user (single annotator)"}
    write_json(C.HUMAN_LABELS, labels)


def clear_label(feedback_id: str) -> None:
    labels = load_labels()
    labels.pop(str(feedback_id), None)
    write_json(C.HUMAN_LABELS, labels)


def labels_frame(sample: pd.DataFrame | None = None) -> pd.DataFrame:
    labels = load_labels()
    rows = [{"feedback_id": k, "human_label": v["label"]} for k, v in labels.items()]
    df = pd.DataFrame(rows, columns=["feedback_id", "human_label"])
    if sample is not None:
        df = df[df["feedback_id"].isin(set(sample["feedback_id"]))]
    return df.reset_index(drop=True)
