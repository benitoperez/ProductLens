"""Data access for the UI: dataset switching, uploaded/synthetic analysis, cached results."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from src import config as C
from src.data_processing import synthetic_dataset
from src.instrumentation import StageTimer
from src.storage import read_csv, write_csv, write_json

ANALYSES = C.OUTPUTS / "analyses"
UPLOADS = C.RAW_DIR / "uploads"
DEMO = C.SYNTHETIC_DIR / "synthetic_demo.csv"
RESEARCH = "Research dataset: Cal AI · Snapchat · ESPN Fantasy"


def slug(name: str) -> str:
    return re.sub(r"\W+", "_", name.strip().lower()).strip("_") or "dataset"


def list_datasets() -> list[str]:
    opts = [RESEARCH]
    if UPLOADS.exists():
        opts += [f"Uploaded: {p.stem}" for p in sorted(UPLOADS.glob("*.csv"))]
    opts.append("Synthetic demo (not real data)")
    return opts


def dataset_kind(choice: str) -> str:
    return "real" if choice == RESEARCH else ("synthetic" if choice.startswith("Synthetic") else "uploaded")


def load_frame(choice: str) -> pd.DataFrame:
    if choice == RESEARCH:
        return read_csv(C.EXPERIMENT_DATASET) if C.EXPERIMENT_DATASET.exists() else pd.DataFrame()
    if choice.startswith("Synthetic"):
        if not DEMO.exists():
            write_csv(DEMO, synthetic_dataset(60))
        return read_csv(DEMO)
    return read_csv(UPLOADS / f"{choice.split(': ', 1)[1]}.csv")


def save_upload(df: pd.DataFrame, name: str) -> str:
    UPLOADS.mkdir(parents=True, exist_ok=True)
    s = slug(name)
    write_csv(UPLOADS / f"{s}.csv", df)
    return f"Uploaded: {s}"


def analysis_dir(choice: str) -> Path:
    return ANALYSES / slug(choice)


def load_results(choice: str) -> dict[str, dict]:
    """Saved pipeline outputs for a dataset: research -> benchmark primary runs."""
    from src.benchmarking import load_primary

    if choice == RESEARCH:
        res = load_primary("primary")
        # interim fallback while the n=900 run is pending: latest completed full run at the largest size
        from src.storage import read_jsonl

        runs = [r for r in read_jsonl(C.RUNS_FILE) if r.get("config") == "full" and not r.get("budget_hit")]
        for k in ("A", "B", "C"):
            if k in res:
                continue
            mine = [r for r in runs if r["pipeline"] == k]
            if not mine:
                continue
            best = max(mine, key=lambda r: (r["sample_size"], r["timestamp"]))
            pf, tf = C.PREDICTIONS_DIR / f"{best['run_id']}.csv", C.THEMES_DIR / f"{best['run_id']}.json"
            if pf.exists():
                p = pd.read_csv(pf, dtype={"feedback_id": str})
                t = json.loads(tf.read_text(encoding="utf-8")) if tf.exists() else {"themes": []}
                res[k] = {"predictions": p[["feedback_id", "sentiment_label", "confidence", "status"]],
                          "assignments": p[["feedback_id", "theme_id"]].fillna({"theme_id": "unassigned"}),
                          "themes": t.get("themes", []), "meta": t.get("meta", {}),
                          "partial": f"interim: full run on {best['sample_size']} reviews"}
        quick = load_primary("primary_quick")
        for k, v in quick.items():  # last resort: quick-run outputs (30 reviews)
            res.setdefault(k, {**v, "partial": "quick-run results only (30 reviews)"})
        return res
    d = analysis_dir(choice)
    out = {}
    for k in ("A", "B", "C", "H"):
        pf, tf = d / f"{k}_predictions.csv", d / f"{k}_themes.json"
        if pf.exists():
            p = pd.read_csv(pf, dtype={"feedback_id": str})
            t = json.loads(tf.read_text(encoding="utf-8")) if tf.exists() else {"themes": [], "meta": {}}
            out[k] = {"predictions": p[["feedback_id", "sentiment_label", "confidence", "status"]],
                      "assignments": p[["feedback_id", "theme_id"]].fillna({"theme_id": "unassigned"}),
                      "themes": t["themes"], "meta": t.get("meta", {})}
    return out


def save_result(choice: str, key: str, res: dict, stages: dict) -> dict:
    d = analysis_dir(choice)
    d.mkdir(parents=True, exist_ok=True)
    preds = res["predictions"].merge(res["assignments"], on="feedback_id", how="left")
    write_csv(d / f"{key}_predictions.csv", preds)
    write_json(d / f"{key}_themes.json", {"themes": res["themes"], "meta": res["theme_meta"],
                                          "timings": stages, "usage": res["ledger"].as_dict()})
    return {"timings": stages, "usage": res["ledger"].as_dict()}


def analyze(choice: str, df: pd.DataFrame, key: str, log, **kw) -> dict:
    """Run one pipeline on an imported dataset and persist the outputs."""
    from src.benchmarking import make_pipeline

    p = make_pipeline(key, **kw)
    ok, why = p.available()
    if not ok:
        raise RuntimeError(why)
    p.load()
    timer = StageTimer()
    res = p.run(df.reset_index(drop=True), timer, log)
    return save_result(choice, key, res, timer.stages)


def analyze_balanced(choice: str, df: pd.DataFrame, claude_llm, threshold: float, log) -> dict:
    from src.balanced import run_balanced

    ok, why = claude_llm.available()
    if not ok:
        raise RuntimeError(why)
    res = run_balanced(df, claude_llm, threshold, log)
    return save_result(choice, "H", res, res["timings"])


def files_signature() -> str:
    """Changes whenever predictions, runs or labels change -> invalidates cached results."""
    paths = [C.RUNS_FILE, C.HUMAN_LABELS, C.EXPERIMENT_DATASET, C.EVAL_DIR / "theme_rubric.json"]
    paths += list(C.PREDICTIONS_DIR.glob("primary*.csv"))
    return "|".join(f"{p.name}:{p.stat().st_mtime_ns}" for p in paths if p.exists())


@st.cache_data(show_spinner=False)
def cached_results(sig: str, watts: float, usd_kwh: float, weights_json: str) -> dict:
    from src.analysis import build_results

    return build_results(watts=watts, usd_kwh=usd_kwh, weights=json.loads(weights_json))
