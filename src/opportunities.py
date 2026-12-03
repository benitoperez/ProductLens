"""Opportunity Signal Score (0-100) and weighting sensitivity analysis.

Computed independently per application and per pipeline, deterministically (no LLM scores).

Components (each in [0, 1]):
- frequency  = theme share of the app's analyzed reviews, divided by the largest theme share in
               that app (so the most-discussed theme scores 1.0).
- negativity = share of the theme's reviews that the SAME pipeline classified as negative.
- recency    = share of the theme's reviews dated in the app's most recent quartile of review dates
               (dates >= 75th percentile). 0.25 is the no-trend expectation.

Score = 100 * sum(w_k * component_k), weights normalized to sum to 1. If no valid dates exist for
an app, recency is excluded and its weight is redistributed proportionally.

The default weights (50/35/15) are heuristic assumptions, not empirically validated coefficients.
The score is a discovery/prioritization proxy, not RICE and not an estimate of business impact.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.clustering import UNASSIGNED
from src.config import DEFAULT_WEIGHTS, SENSITIVITY_SCENARIOS


def normalize_weights(weights: dict, has_dates: bool = True) -> dict:
    w = {k: float(max(0.0, weights.get(k, 0.0))) for k in ("frequency", "negativity", "recency")}
    if not has_dates:
        w["recency"] = 0.0
    total = sum(w.values())
    if total <= 0:
        raise ValueError("At least one usable weight must be positive.")
    return {k: v / total for k, v in w.items()}


def compute_components(app_df: pd.DataFrame, assignments: pd.DataFrame, sentiments: pd.DataFrame,
                       themes: list[dict]) -> pd.DataFrame:
    """One row per theme with raw counts and the three components."""
    d = app_df[["feedback_id", "review_date"]].merge(assignments, on="feedback_id", how="left") \
        .merge(sentiments[["feedback_id", "sentiment_label"]], on="feedback_id", how="left")
    d["theme_id"] = d["theme_id"].fillna(UNASSIGNED)
    n_total = len(d)
    dates = pd.to_datetime(d["review_date"], errors="coerce", utc=True)
    has_dates = dates.notna().sum() >= max(5, int(0.5 * n_total))
    cutoff = dates.quantile(0.75) if has_dates else None
    d["recent"] = (dates >= cutoff) if has_dates else False
    meta = {t["theme_id"]: t for t in themes}
    rows = []
    for tid, g in d[d["theme_id"].isin(meta.keys())].groupby("theme_id"):
        n = len(g)
        labelled = g["sentiment_label"].notna().sum()
        rows.append({
            "theme_id": tid, "theme_name": meta[tid]["theme_name"], "n_reviews": n,
            "share": n / n_total if n_total else 0.0,
            "n_negative": int((g["sentiment_label"] == "negative").sum()),
            "n_neutral": int((g["sentiment_label"] == "neutral").sum()),
            "n_positive": int((g["sentiment_label"] == "positive").sum()),
            "negativity": float((g["sentiment_label"] == "negative").sum() / labelled) if labelled else 0.0,
            "recency": float(g["recent"].mean()) if has_dates else np.nan,
        })
    comp = pd.DataFrame(rows)
    if comp.empty:
        return comp
    comp["frequency"] = comp["share"] / comp["share"].max()
    comp.attrs["has_dates"] = bool(has_dates)
    comp.attrs["n_total"] = n_total
    comp.attrs["unassigned_share"] = float((d["theme_id"] == UNASSIGNED).mean())
    return comp


def score(comp: pd.DataFrame, weights: dict | None = None) -> pd.DataFrame:
    if comp.empty:
        return comp
    has_dates = comp.attrs.get("has_dates", comp["recency"].notna().any())
    w = normalize_weights(weights or DEFAULT_WEIGHTS, has_dates)
    rec = comp["recency"].fillna(0.0)
    out = comp.copy()
    out["score"] = 100 * (w["frequency"] * out["frequency"] + w["negativity"] * out["negativity"]
                          + w["recency"] * rec)
    out["score"] = out["score"].round(2)
    out = out.sort_values(["score", "n_reviews"], ascending=[False, False]).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    out.attrs.update(comp.attrs)
    out.attrs["weights_used"] = w
    return out


def sensitivity(comp: pd.DataFrame, scenarios: dict | None = None, top_k: int = 3) -> tuple[pd.DataFrame, dict]:
    """Rank each theme under every weighting scenario.

    Returns (per-theme table, summary). Per theme: rank per scenario, average rank, rank range
    (max - min), and the number/share of scenarios where it appears in the top `top_k`.
    Stability = robustness to weighting assumptions, NOT evidence of business impact.
    """
    scenarios = scenarios or SENSITIVITY_SCENARIOS
    if comp.empty:
        return pd.DataFrame(), {}
    ranks = {}
    for name, w in scenarios.items():
        s = score(comp, w)
        ranks[name] = s.set_index("theme_id")["rank"]
    table = pd.DataFrame(ranks)
    table.insert(0, "theme_name", comp.set_index("theme_id").loc[table.index, "theme_name"])
    rank_cols = list(scenarios.keys())
    table["avg_rank"] = table[rank_cols].mean(axis=1).round(2)
    table["rank_range"] = table[rank_cols].max(axis=1) - table[rank_cols].min(axis=1)
    table["top3_count"] = (table[rank_cols] <= top_k).sum(axis=1)
    table["top3_share"] = (table["top3_count"] / len(rank_cols)).round(2)
    table = table.sort_values(["Baseline", "avg_rank"]).reset_index().rename(columns={"index": "theme_id"})

    from scipy.stats import kendalltau, spearmanr

    base = table["Baseline"]
    corr = {}
    for name in rank_cols:
        if name == "Baseline" or len(table) < 3:
            continue
        rho = spearmanr(base, table[name]).statistic
        tau = kendalltau(base, table[name]).statistic
        corr[name] = {"spearman_rho": None if np.isnan(rho) else round(float(rho), 3),
                      "kendall_tau": None if np.isnan(tau) else round(float(tau), 3)}
    base_top = set(table.loc[table["Baseline"] <= top_k, "theme_id"])
    summary = {
        "n_themes": int(len(table)), "scenarios": scenarios, "rank_correlation_vs_baseline": corr,
        "baseline_top3_always_top3": int(table.loc[table["theme_id"].isin(base_top), "top3_count"]
                                         .eq(len(rank_cols)).sum()),
        "max_rank_range": int(table["rank_range"].max()),
        "mean_rank_range": round(float(table["rank_range"].mean()), 2),
        "stable_leaders": table.loc[table["top3_count"] == len(rank_cols), "theme_name"].tolist(),
    }
    return table, summary
