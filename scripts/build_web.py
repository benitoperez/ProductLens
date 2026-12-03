"""Build the read-only static dashboard in web/ from saved results (no model inference).

    python scripts/build_web.py

Writes web/data/results.json and copies outputs/charts/*.png to web/charts/. Contains only public
review text, aggregate metrics and human labels' derived metrics. Never reads .env or user uploads.

Result basis: the stored "primary" run (trial 1 at n=900) per pipeline. If a pipeline has no primary
run yet, the latest completed full run at its largest sample size is used and the basis is recorded
in `basis` so the page can say so. Human-reference accuracy uses predictions that cover all labeled
reviews (primary, else the quick run on exactly the 30 labeled reviews), also recorded in `basis`.
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src import analysis as AN  # noqa: E402
from src import benchmarking as BM  # noqa: E402
from src import config as C  # noqa: E402

WEB = ROOT / "web"
BASIS: dict[str, dict] = {}


def _from_run_file(run_id: str) -> dict:
    d = pd.read_csv(C.PREDICTIONS_DIR / f"{run_id}.csv", dtype={"feedback_id": str})
    t = json.loads((C.THEMES_DIR / f"{run_id}.json").read_text(encoding="utf-8"))
    return {"predictions": d[["feedback_id", "sentiment_label", "confidence", "status"]],
            "assignments": d[["feedback_id", "theme_id"]].fillna({"theme_id": "unassigned"}),
            "themes": t.get("themes", []), "meta": t.get("meta", {})}


def fallback_primary(tag: str = "primary") -> dict[str, dict]:
    """Primary runs where they exist, else the latest completed full run at the largest size."""
    out = BM.load_primary(tag)
    for k in out:
        BASIS.setdefault(k, {})["analysis"] = "primary run (trial 1, largest sample)"
    runs = BM.load_runs()
    if runs.empty:
        return out
    full = runs[(runs["config"] == "full") & (~runs["budget_hit"].astype(bool))]
    for k in ("A", "B", "C"):
        if k in out:
            continue
        g = full[full["pipeline"] == k]
        if g.empty:
            continue
        g = g[g["sample_size"] == g["sample_size"].max()].sort_values("timestamp")
        rid = g.iloc[-1]["run_id"]
        if (C.PREDICTIONS_DIR / f"{rid}.csv").exists():
            out[k] = _from_run_file(rid)
            BASIS.setdefault(k, {})["analysis"] = (f"interim: completed full run at n={int(g.iloc[-1]['sample_size'])} "
                                                   f"(trial {int(g.iloc[-1]['trial_number'])}); 900-review run pending")
    return out


def clean(o):
    """JSON-safe: NaN/inf -> None, numpy -> python, keys -> str."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        try:
            o = o.item()
        except Exception:
            pass
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    return o


def quotes_for(theme: dict, by_id: pd.DataFrame, n: int = 3, max_chars: int = 280) -> list[dict]:
    ids = list(dict.fromkeys(theme.get("representative_feedback_ids", []) + theme.get("associated_feedback_ids", [])))
    out = []
    for fid in ids:
        if fid not in by_id.index:
            continue
        txt = str(by_id.loc[fid, "cleaned_feedback_text"])
        if len(txt) > max_chars:
            txt = txt[:max_chars].rsplit(" ", 1)[0] + "…"
        out.append({"id": fid, "text": txt, "date": str(by_id.loc[fid, "review_date"])[:10]})
        if len(out) == n:
            break
    return out


def human_eval_fallback(res: dict, df: pd.DataFrame) -> None:
    """If the analysis set did not cover all labeled reviews, evaluate on the quick-run predictions
    (which were produced on exactly the 30 labeled reviews). Never mixes runs within a pipeline."""
    from src.evaluation import human_reference_evaluation
    from src.labeling import labels_frame
    from src.storage import read_csv

    sample = read_csv(C.HUMAN_SAMPLE) if C.HUMAN_SAMPLE.exists() else None
    human = labels_frame(sample)
    if human.empty:
        return
    have = set((res.get("human_eval") or {}).get("overall", {}) or {})
    prim = fallback_primary()
    quick = BM.load_primary("primary_quick")
    preds = {}
    for k in ("A", "B", "C"):
        src = None
        if k in prim and set(human["feedback_id"]) <= set(prim[k]["predictions"]["feedback_id"]):
            src, note = prim[k], BASIS.get(k, {}).get("analysis", "primary")
        elif k in quick and set(human["feedback_id"]) <= set(quick[k]["predictions"]["feedback_id"]):
            src, note = quick[k], "quick run on the 30 labeled reviews (1 trial)"
        if src is not None:
            preds[k] = src["predictions"]
            BASIS.setdefault(k, {})["accuracy"] = note
    if preds and set(preds) != have:
        res["human_eval"] = human_reference_evaluation(human, preds, df)
        res["hypotheses"] = AN.evaluate_hypotheses({**res, "h4_subset": AN._h4_subset(human, preds, df)})
        res["effects"] = AN._effects(res)
        if "A" in preds:
            res["hybrid"] = AN.hybrid_routing(preds, human, res.get("costs", {}), res.get("timing", []))


def main() -> None:
    AN.load_primary = fallback_primary  # analysis imported the name directly; patch it there
    res = AN.build_results()
    if res.get("status") == "no_dataset":
        print("No dataset; run scripts/collect_reviews.py first.")
        return
    df = BM.load_dataset()
    human_eval_fallback(res, df)
    by_id = df.set_index("feedback_id")
    primary = fallback_primary()

    he = res.get("human_eval") or {}
    overall = {k: {kk: v.get(kk) for kk in ("n", "correct", "accuracy", "ci_low", "ci_high", "macro_f1",
                                            "failed_predictions", "per_class", "confusion_matrix")}
               for k, v in (he.get("overall") or {}).items()}
    by_app = {a: {k: {kk: m.get(kk) for kk in ("n", "accuracy", "ci_low", "ci_high")} for k, m in per.items()}
              for a, per in (he.get("by_app") or {}).items()}

    opps = {}
    for pl, apps in (res.get("opportunities") or {}).items():
        themes = {t["theme_id"]: t for t in primary.get(pl, {}).get("themes", [])}
        for app, o in apps.items():
            top = []
            for r in o["ranking"]:
                t = themes.get(r["theme_id"], {})
                top.append({"rank": r["rank"], "theme_name": r["theme_name"], "score": r["score"],
                            "n_reviews": r["n_reviews"], "share": r["share"], "negativity": r["negativity"],
                            "recency": r["recency"], "frequency": r["frequency"],
                            "n_negative": r["n_negative"], "n_neutral": r["n_neutral"], "n_positive": r["n_positive"],
                            "keywords": t.get("keywords", [])[:6],
                            "description": t.get("theme_description", ""), "quotes": quotes_for(t, by_id)})
            sens_cols = ["theme_name", *C.SENSITIVITY_SCENARIOS, "avg_rank", "rank_range", "top3_count", "top3_share"]
            sens = [{c: s.get(c) for c in sens_cols} for s in o["sensitivity"][:8]]
            opps.setdefault(pl, {})[app] = {"top": top, "weights_used": o["weights_used"], "has_dates": o["has_dates"],
                                            "unassigned_share": o["unassigned_share"], "sensitivity": sens,
                                            "sensitivity_summary": o["sensitivity_summary"]}

    manifest = res["dataset"].get("manifest", {})
    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "basis": BASIS,
        "pipelines": {k: {"name": C.PIPELINES[k], "short": C.PIPELINE_SHORT[k], "color": C.PIPELINE_COLORS[k]}
                      for k in ("A", "B", "C")},
        "apps": {a.product_id: {"name": a.product_name, "category": a.product_category} for a in C.APPS},
        "dataset": {"n": res["dataset"]["n"], "by_app": res["dataset"]["by_app"],
                    "source": manifest.get("source"), "selection": manifest.get("selection"),
                    "collected_at": manifest.get("collected_at"), "dataset_hash": manifest.get("dataset_hash"),
                    "apple_status": manifest.get("apple_app_store_rss_status"),
                    "apps": manifest.get("apps", {})},
        "human": res.get("human"),
        "human_eval": {"overall": overall, "by_app": by_app, "significance": he.get("significance", []),
                       "bootstrap": he.get("bootstrap", []),
                       "equal_weight_app_accuracy": he.get("equal_weight_app_accuracy")},
        "agreement": res.get("agreement"), "n_disagreements": res.get("n_disagreements"),
        "sentiment_distribution": res.get("sentiment_distribution"),
        "timing": res.get("timing"), "stages": res.get("stages"), "resources": res.get("resources"),
        "reliability": res.get("reliability"), "consistency": res.get("consistency"),
        "costs": res.get("costs"), "effects": res.get("effects"), "hypotheses": res.get("hypotheses"),
        "hybrid": res.get("hybrid"),
        "h4": {k: (res.get("h4_subset") or {}).get(k) for k in ("n", "accuracy")},
        "theme_descriptives": res.get("theme_descriptives"), "theme_agreement": res.get("theme_agreement"),
        "hosted_spend_total_usd": res.get("hosted_spend_total_usd"),
        "uncompleted": res.get("uncompleted", []), "hardware": res.get("hardware"), "models": res.get("models"),
        "pricing": {"model": C.CLAUDE_MODEL, "per_mtok": C.CLAUDE_PRICING.get(C.CLAUDE_MODEL), "date": C.PRICING_DATE},
        "weights_default": C.DEFAULT_WEIGHTS, "scenarios": C.SENSITIVITY_SCENARIOS,
        "opportunities": opps,
    }
    for c in out["sentiment_distribution"] or {}:
        pass
    (WEB / "data").mkdir(parents=True, exist_ok=True)
    text = json.dumps(clean(out), indent=1, allow_nan=False)
    assert "sk-ant-" not in text, "refusing to write a secret-looking value"
    (WEB / "data" / "results.json").write_text(text, encoding="utf-8")
    charts = WEB / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    for f in charts.glob("*.png"):
        f.unlink()
    n = 0
    for f in sorted(C.CHART_DIR.glob("*.png")):
        shutil.copy2(f, charts / f.name)
        n += 1
    print(f"web/data/results.json written ({len(text) / 1024:.0f} KB); {n} charts copied; basis: {BASIS}")


if __name__ == "__main__":
    main()
