"""Balanced mode: the specialized model labels every review; reviews it is unsure about
(confidence below a cut-off) are re-labeled by Claude. Topics come from the specialized model.

Two entry points:
- combine(): build balanced results from saved specialized + Claude predictions (no new calls).
- run_balanced(): run it live on a new dataset.
"""
from __future__ import annotations

import pandas as pd

DEFAULT_THRESHOLD = 0.8


def combine(a: dict, c: dict, threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Merge saved results: A's labels, replaced by C's where A's confidence < threshold."""
    pa = a["predictions"].copy()
    pc = c["predictions"].set_index("feedback_id")["sentiment_label"]
    route = pa["confidence"].fillna(0).astype(float) < threshold
    alt = pa["feedback_id"].map(pc)
    use = route & alt.notna()
    pa.loc[use, "sentiment_label"] = alt[use]
    pa["routed_to_claude"] = route
    return {"predictions": pa, "assignments": a["assignments"], "themes": a["themes"],
            "meta": {**a.get("meta", {}), "threshold": threshold, "share_to_claude": float(route.mean())}}


def run_balanced(df: pd.DataFrame, claude_llm, threshold: float = DEFAULT_THRESHOLD, log=lambda s: None) -> dict:
    """Live run on a new dataset. Returns the same shape as a pipeline run plus routing info."""
    from src.benchmarking import PipelineA
    from src.instrumentation import StageTimer
    from src.models.llm_base import UsageLedger
    from src.sentiment import classify_llm

    df = df.reset_index(drop=True)
    pa = PipelineA()
    pa.load()
    timer = StageTimer()
    res = pa.run(df, timer, log)
    preds = res["predictions"]
    route = preds["confidence"].fillna(0).astype(float) < threshold
    unsure = df[df["feedback_id"].isin(preds.loc[route, "feedback_id"])]
    ledger = UsageLedger()
    if len(unsure):
        log(f"Sending {len(unsure)} of {len(df)} reviews to Claude")
        with timer.stage("claude_relabel"):
            cl = classify_llm(claude_llm, unsure, ledger=ledger, log=log,
                              cost_fn=claude_llm.call_cost)
        got = cl.dropna(subset=["sentiment_label"]).set_index("feedback_id")["sentiment_label"]
        m = preds["feedback_id"].map(got)
        preds.loc[m.notna(), "sentiment_label"] = m[m.notna()]
    preds["routed_to_claude"] = route
    res.update({"predictions": preds, "ledger": ledger,
                "theme_meta": {**res["theme_meta"], "threshold": threshold, "share_to_claude": float(route.mean())}})
    res["timings"] = timer.stages
    return res
