"""Evaluation: human-reference accuracy metrics, inter-model agreement, theme agreement.

Accuracy and F1 are computed ONLY on independently human-labeled reviews. Failed or missing
predictions count as incorrect (and are reported). Everything else is agreement, not accuracy.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, cohen_kappa_score, confusion_matrix, \
    normalized_mutual_info_score, precision_recall_fscore_support

from src.clustering import UNASSIGNED
from src.config import SENTIMENT_LABELS
from src.statistics import bootstrap_diff_ci, pairwise_mcnemar, wilson_ci

LABELS = list(SENTIMENT_LABELS)


def sentiment_metrics(y_true: list[str], y_pred: list[str | None]) -> dict:
    y_true = list(y_true)
    pred = ["__failed__" if p is None or (isinstance(p, float) and np.isnan(p)) else p for p in y_pred]
    n = len(y_true)
    correct = np.array([t == p for t, p in zip(y_true, pred)])
    k = int(correct.sum())
    lo, hi = wilson_ci(k, n)
    p, r, f, s = precision_recall_fscore_support(y_true, pred, labels=LABELS, zero_division=0)
    present = [i for i, lab in enumerate(LABELS) if lab in set(y_true)]
    cm = confusion_matrix(y_true, [x if x in LABELS else "__failed__" for x in pred],
                          labels=LABELS + ["__failed__"])[:len(LABELS)]
    return {
        "n": n, "correct": k, "incorrect": n - k, "failed_predictions": int(sum(x == "__failed__" for x in pred)),
        "accuracy": k / n if n else float("nan"), "ci_low": lo, "ci_high": hi,
        "macro_f1": float(np.mean([f[i] for i in present])) if present else float("nan"),
        "macro_f1_note": "macro average over classes present in the human reference set",
        "per_class": {lab: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                            "support": int(s[i])} for i, lab in enumerate(LABELS)},
        "confusion_matrix": {"labels": LABELS, "pred_labels": LABELS + ["failed"], "matrix": cm.tolist()},
        "correct_vector": correct.tolist(),
    }


def human_reference_evaluation(human: pd.DataFrame, preds: dict[str, pd.DataFrame],
                               meta: pd.DataFrame | None = None) -> dict:
    """human: [feedback_id, human_label]; preds: pipeline -> [feedback_id, sentiment_label]."""
    out = {"n_labels": int(len(human)), "overall": {}, "by_app": {}, "significance": [], "bootstrap": []}
    if human.empty:
        return out
    correct = {}
    for pl, pdf in preds.items():
        m = human.merge(pdf[["feedback_id", "sentiment_label"]], on="feedback_id", how="left")
        met = sentiment_metrics(m["human_label"].tolist(), m["sentiment_label"].tolist())
        out["overall"][pl] = met
        correct[pl] = np.array(met["correct_vector"])
        if meta is not None:
            mm = m.merge(meta[["feedback_id", "product_id"]], on="feedback_id", how="left")
            for app, g in mm.groupby("product_id"):
                out["by_app"].setdefault(app, {})[pl] = sentiment_metrics(g["human_label"].tolist(),
                                                                          g["sentiment_label"].tolist())
    if len(correct) >= 2:
        out["significance"] = pairwise_mcnemar(correct)
        for x, y in combinations(sorted(correct), 2):
            out["bootstrap"].append({"pair": f"{x} vs {y}", **bootstrap_diff_ci(correct[x], correct[y])})
    # equal-weight app-level average accuracy (secondary aggregation)
    if out["by_app"]:
        out["equal_weight_app_accuracy"] = {
            pl: float(np.mean([out["by_app"][a][pl]["accuracy"] for a in out["by_app"] if pl in out["by_app"][a]]))
            for pl in preds}
    return out


def agreement(preds: dict[str, pd.DataFrame]) -> dict:
    """Pairwise agreement and Cohen's kappa on reviews where both pipelines produced a label."""
    res = {}
    for x, y in combinations(sorted(preds), 2):
        m = preds[x][["feedback_id", "sentiment_label"]].merge(
            preds[y][["feedback_id", "sentiment_label"]], on="feedback_id", suffixes=("_a", "_b")).dropna()
        if m.empty:
            continue
        agree = (m["sentiment_label_a"] == m["sentiment_label_b"]).mean()
        kappa = cohen_kappa_score(m["sentiment_label_a"], m["sentiment_label_b"], labels=LABELS)
        res[f"{x} vs {y}"] = {"n": int(len(m)), "agreement": float(agree),
                              "cohen_kappa": None if np.isnan(kappa) else float(kappa)}
    if len(preds) >= 3:
        frames = [p[["feedback_id", "sentiment_label"]].rename(columns={"sentiment_label": k}) for k, p in preds.items()]
        all_m = frames[0]
        for f in frames[1:]:
            all_m = all_m.merge(f, on="feedback_id")
        all_m = all_m.dropna()
        if len(all_m):
            cols = list(preds)
            res["all_three"] = {"n": int(len(all_m)),
                                "unanimous": float((all_m[cols].nunique(axis=1) == 1).mean())}
    return res


def disagreements(preds: dict[str, pd.DataFrame], base: pd.DataFrame) -> pd.DataFrame:
    m = base[["feedback_id", "product_name", "cleaned_feedback_text", "star_rating"]].copy()
    for k, p in preds.items():
        m = m.merge(p[["feedback_id", "sentiment_label"]].rename(columns={"sentiment_label": f"pred_{k}"}),
                    on="feedback_id", how="left")
    cols = [c for c in m.columns if c.startswith("pred_")]
    m["n_distinct"] = m[cols].nunique(axis=1, dropna=False)
    return m[m["n_distinct"] > 1].reset_index(drop=True)


def theme_agreement(assignments: dict[str, pd.DataFrame], base: pd.DataFrame) -> dict:
    """Adjusted Rand Index and NMI between pipelines' dominant-theme assignments, per app.

    Computed (a) over all reviews with 'unassigned' as its own group, and (b) over reviews both
    pipelines assigned. This measures grouping similarity, NOT correctness.
    """
    out = {}
    for app, g in base.groupby("product_id"):
        ids = g["feedback_id"]
        app_res = {}
        for x, y in combinations(sorted(assignments), 2):
            a = assignments[x].set_index("feedback_id")["theme_id"].reindex(ids).fillna(UNASSIGNED)
            b = assignments[y].set_index("feedback_id")["theme_id"].reindex(ids).fillna(UNASSIGNED)
            both = (a != UNASSIGNED) & (b != UNASSIGNED)
            app_res[f"{x} vs {y}"] = {
                "ari_all": float(adjusted_rand_score(a, b)), "nmi_all": float(normalized_mutual_info_score(a, b)),
                "n_both_assigned": int(both.sum()),
                "ari_both_assigned": float(adjusted_rand_score(a[both], b[both])) if both.sum() > 1 else None,
            }
        out[app] = app_res
    return out


def theme_descriptives(assign: pd.DataFrame, themes: list[dict], base: pd.DataFrame) -> dict:
    out = {}
    m = base[["feedback_id", "product_id"]].merge(assign, on="feedback_id", how="left")
    m["theme_id"] = m["theme_id"].fillna(UNASSIGNED)
    tset = {t["theme_id"] for t in themes}
    for app, g in m.groupby("product_id"):
        assigned = g["theme_id"].isin(tset)
        sizes = g.loc[assigned, "theme_id"].value_counts()
        out[app] = {"n_reviews": int(len(g)), "n_themes": int(sizes.size), "coverage": float(assigned.mean()),
                    "unassigned_pct": float(1 - assigned.mean()),
                    "median_theme_size": float(sizes.median()) if len(sizes) else 0.0,
                    "largest_theme_share": float(sizes.max() / len(g)) if len(sizes) else 0.0,
                    "sizes": sizes.tolist()}
    return out
