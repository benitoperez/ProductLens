"""Benchmark orchestration for Pipelines A, B, C.

Controlled variables: identical records, task definitions, label set, output contract, and
downstream scoring for all pipelines. Model-specific execution settings (batch sizes, context
windows, quantization, devices) are recorded in every run record rather than claimed equal.

Measurement boundary for `total_processing_time`: from the first input text being handed to
the pipeline until validated sentiment labels and theme assignments exist for every app.
Model loading/initialization is measured separately and excluded.
"""
from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from typing import Callable

import numpy as np
import pandas as pd

from src import config as C
from src.clustering import cluster_embeddings, describe_clusters, themes_from_clusters
from src.instrumentation import (ResourceMonitor, StageTimer, dependency_versions, gpu_temperature_c,
                                 hardware_info, hf_model_size_mb)
from src.models.hosted_llm import ClaudeLLM, SpendGuard, cost_usd, estimate_tokens
from src.models.llm_base import BudgetExceeded, UsageLedger
from src.models.local_llm import OllamaLLM
from src.sentiment import SENTIMENT_PROMPT, classify_llm, classify_specialized
from src.storage import append_jsonl, dataset_hash, read_csv, read_jsonl, write_csv, write_json
from src.themes import THEME_PROMPT, discover_themes_llm

Log = Callable[[str], None]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_dataset() -> pd.DataFrame:
    return read_csv(C.EXPERIMENT_DATASET)


def nested_samples(df: pd.DataFrame, sizes: tuple[int, ...], seed: int = C.RANDOM_SEED) -> dict[int, pd.DataFrame]:
    """Nested, app-proportional samples: each smaller sample is a subset of the larger ones."""
    total = len(df)
    perms = {app: g.sample(frac=1.0, random_state=seed) for app, g in df.groupby("product_id", sort=True)}
    out = {}
    for size in sorted(sizes):
        size = min(size, total)
        alloc = {app: int(round(size * len(g) / total)) for app, g in perms.items()}
        diff = size - sum(alloc.values())
        for app in sorted(perms, key=lambda a: -len(perms[a]))[:abs(diff)]:
            alloc[app] += int(np.sign(diff))
        out[size] = pd.concat([perms[a].iloc[:alloc[a]] for a in sorted(perms)]).reset_index(drop=True)
    return out


# ------------------------------------------------------------------------------------------
class PipelineA:
    key = "A"

    def __init__(self, device: str | None = None):
        from src.models.specialized import Embedder, SentimentClassifier, pick_device

        self.device = device or pick_device()
        self.clf = SentimentClassifier(device=self.device)
        self.emb = Embedder(device=self.device)

    def available(self) -> tuple[bool, str]:
        return True, "ok"

    def download(self) -> float:
        """Fetch weights into the local HF cache (no-op when cached). Timed separately from loading."""
        from huggingface_hub import snapshot_download

        t0 = time.perf_counter()
        for mid in (C.SENTIMENT_MODEL, C.EMBEDDING_MODEL):
            snapshot_download(mid)
        return time.perf_counter() - t0

    def load(self) -> float:
        self.download_seconds = self.download()
        return self.clf.load() + self.emb.load()

    def warmup(self) -> None:
        self.clf.predict(["warm up"])
        self.emb.encode(["warm up"])

    def identifiers(self) -> dict:
        return {"exact_model_identifier": f"{C.SENTIMENT_MODEL} + {C.EMBEDDING_MODEL} + HDBSCAN",
                "quantization": "none (fp32 classifier, fp16 embeddings on CUDA)" if self.device == "cuda"
                else "none (fp32)",
                "inference_settings": {"device": self.device, "classifier_batch": self.clf.batch_size,
                                       "classifier_max_tokens": self.clf.max_length,
                                       "embed_batch": self.emb.batch_size, "embed_max_seq": self.emb.max_seq_length,
                                       "embedding_instruction": True, "pca_dims": 15,
                                       "hdbscan": "leaf selection, min_cluster_size=max(4,min(15,n//25))"},
                "batch_size": self.clf.batch_size,
                "model_storage_mb": {C.SENTIMENT_MODEL: hf_model_size_mb(C.SENTIMENT_MODEL),
                                     C.EMBEDDING_MODEL: hf_model_size_mb(C.EMBEDDING_MODEL)}}

    def run(self, df: pd.DataFrame, timer: StageTimer, log: Log, **_) -> dict:
        from src.models.specialized import sync

        s = lambda: sync(self.device)  # noqa: E731
        with timer.stage("preprocessing"):
            texts = df["cleaned_feedback_text"].tolist()
        with timer.stage("sentiment_inference", s):
            preds = classify_specialized(self.clf, df)
        with timer.stage("embedding", s):
            emb = self.emb.encode(texts)
        assigns, themes, meta = [], [], {}
        with timer.stage("theme_discovery"):
            for app, idx in df.groupby("product_id", sort=True).groups.items():
                pos = df.index.get_indexer(idx)
                sub = df.iloc[pos]
                labels, params = cluster_embeddings(emb[pos])
                desc = describe_clusters(sub["cleaned_feedback_text"].tolist(), labels, emb[pos])
                a, t = themes_from_clusters(sub, labels, desc, prefix=f"A-{app}")
                assigns.append(a)
                themes.extend({**x, "product_id": app} for x in t)
                meta[app] = {**params, "n_clusters": len(desc), "outliers": int((labels < 0).sum())}
        log("Pipeline A done")
        return {"predictions": preds, "assignments": pd.concat(assigns, ignore_index=True), "themes": themes,
                "theme_meta": meta, "ledger": UsageLedger(), "budget_hit": False}


class _LLMPipeline:
    key = "?"

    def __init__(self, llm, sentiment_batch: int = 20, theme_batch: int = 40, theme_max_chars: int = 500):
        self.llm = llm
        self.sentiment_batch = sentiment_batch
        self.theme_batch = theme_batch
        self.theme_max_chars = theme_max_chars

    def available(self):
        return self.llm.available()

    def load(self) -> float:
        return self.llm.load()

    def warmup(self) -> None:
        pass

    def _cost_fn(self):
        return None

    def identifiers(self) -> dict:
        info = self.llm.model_info()
        return {"exact_model_identifier": f"{info.get('model')}" + (f" (digest {info['digest']})"
                                                                    if info.get("digest") else ""),
                "quantization": info.get("quantization"),
                "inference_settings": {**self.llm.settings(), "sentiment_batch": self.sentiment_batch,
                                       "theme_batch": self.theme_batch, "theme_review_max_chars": self.theme_max_chars},
                "batch_size": self.sentiment_batch, "model_storage_mb": round((info.get("size_bytes") or 0) / 2**20, 1)
                or None}

    def run(self, df: pd.DataFrame, timer: StageTimer, log: Log, **_) -> dict:
        ledger = UsageLedger()
        cf = self._cost_fn()
        with timer.stage("preprocessing"):
            pass  # text already cleaned; batching happens inside each task
        with timer.stage("sentiment_inference"):
            preds = classify_llm(self.llm, df, self.sentiment_batch, ledger, log, cf)
        budget_hit = preds.attrs.get("budget_hit", False)
        assigns, themes, meta = [], [], {}
        with timer.stage("theme_discovery"):
            for app, sub in df.groupby("product_id", sort=True):
                if budget_hit:
                    assigns.append(pd.DataFrame({"feedback_id": sub["feedback_id"], "theme_id": "not_run_budget"}))
                    continue
                a, t, m = discover_themes_llm(self.llm, sub, prefix=f"{self.key}-{app}", batch_size=self.theme_batch,
                                              max_chars=self.theme_max_chars, ledger=ledger, log=log, cost_fn=cf)
                assigns.append(a)
                themes.extend({**x, "product_id": app} for x in t)
                meta[app] = m
                budget_hit = budget_hit or m.get("budget_hit", False)
        log(f"Pipeline {self.key} done")
        return {"predictions": preds, "assignments": pd.concat(assigns, ignore_index=True), "themes": themes,
                "theme_meta": meta, "ledger": ledger, "budget_hit": budget_hit}


class PipelineB(_LLMPipeline):
    key = "B"

    def __init__(self, **kw):
        super().__init__(OllamaLLM(), **kw)

    def warmup(self) -> None:
        from src.models.llm_base import SENTIMENT_SCHEMA

        self.llm.complete_json(SENTIMENT_PROMPT, '<review id="r1">warm up</review>', SENTIMENT_SCHEMA, 50)


class PipelineC(_LLMPipeline):
    key = "C"

    def __init__(self, api_key: str | None = None, guard: SpendGuard | None = None, authorized: bool = False,
                 model: str | None = None, pricing: dict | None = None, **kw):
        super().__init__(ClaudeLLM(model=model or C.CLAUDE_MODEL, api_key=api_key, guard=guard,
                                   authorized=authorized, pricing=pricing), **kw)

    def _cost_fn(self):
        return self.llm.call_cost


def make_pipeline(key: str, **kw):
    if key == "A":
        return PipelineA()
    if key == "B":
        return PipelineB(sentiment_batch=kw.get("sentiment_batch", 20), theme_batch=kw.get("theme_batch", 40))
    if key == "C":
        return PipelineC(api_key=kw.get("api_key"), guard=kw.get("guard"), authorized=kw.get("authorized", False),
                         model=kw.get("model"), pricing=kw.get("pricing"),
                         sentiment_batch=kw.get("sentiment_batch", 20), theme_batch=kw.get("theme_batch", 40))
    raise KeyError(key)


# ------------------------------------------------------------------------------------------
def estimate_hosted_cost(df: pd.DataFrame, sizes: tuple[int, ...], trials: int, model: str = C.CLAUDE_MODEL,
                         sentiment_batch: int = 20, theme_batch: int = 40) -> dict:
    """Pre-run estimate of Claude spend from character counts (actual usage is recorded later)."""
    samples = nested_samples(df, sizes)
    per_size = {}
    for size, s in samples.items():
        chars = s["cleaned_feedback_text"].str.len().clip(upper=1500).sum()
        theme_chars = s["cleaned_feedback_text"].str.len().clip(upper=500).sum()
        n_sent_calls = int(np.ceil(len(s) / sentiment_batch))
        n_theme_calls = sum(int(np.ceil(len(g) / theme_batch)) + (1 if len(g) > theme_batch else 0)
                            for _, g in s.groupby("product_id"))
        in_tok = (estimate_tokens("x" * int(chars)) + n_sent_calls * estimate_tokens(SENTIMENT_PROMPT)
                  + estimate_tokens("x" * int(theme_chars)) + n_theme_calls * estimate_tokens(THEME_PROMPT) + 300 * 3)
        out_tok = len(s) * 14 + len(s) * 12 + n_theme_calls * 500
        per_size[size] = {"input_tokens": int(in_tok), "output_tokens": int(out_tok),
                          "usd_per_trial": round(cost_usd(model, int(in_tok), int(out_tok)), 4)}
    total = sum(v["usd_per_trial"] for v in per_size.values()) * trials
    return {"model": model, "per_size": per_size, "trials": trials, "estimated_total_usd": round(total, 3)}


def run_benchmark(cfg: C.BenchmarkConfig, df: pd.DataFrame | None = None, log: Log = print,
                  api_key: str | None = None, authorize_hosted: bool = False, primary_size: int | None = None,
                  dataset_identifier: str = "experiment_dataset", restrict_ids: list[str] | None = None,
                  resume: bool = True) -> dict:
    """Run every requested pipeline x sample size x trial. Returns a summary dict.

    resume=True skips (pipeline, size, trial) combinations already completed for this config and
    dataset hash, so an interrupted benchmark (crash, shutdown) continues instead of restarting.
    """
    df = load_dataset() if df is None else df
    if restrict_ids is not None:
        df = df[df["feedback_id"].isin(set(restrict_ids))].reset_index(drop=True)
    ds_hash = dataset_hash(df)
    samples = nested_samples(df, cfg.sample_sizes, cfg.seed)
    hw, deps = hardware_info(), dependency_versions()
    guard = SpendGuard(limit_usd=cfg.spend_limit_usd)
    primary_size = primary_size or max(samples)
    pipes, load_times, skipped = {}, {}, {}
    for key in cfg.pipelines:
        p = make_pipeline(key, api_key=api_key, guard=guard, authorized=authorize_hosted,
                          sentiment_batch=cfg.sentiment_batch_size, theme_batch=cfg.theme_batch_size)
        ok, why = p.available()
        if not ok:
            skipped[key] = why
            log(f"Skipping pipeline {key}: {why}")
            continue
        log(f"Loading pipeline {key} ...")
        load_times[key] = p.load()
        p.warmup()
        pipes[key] = p
        log(f"Pipeline {key} loaded in {load_times[key]:.1f}s")

    batch_id = f"{cfg.name}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    records, uncompleted = [], []
    done = completed_runs(cfg.name, ds_hash) if resume else set()
    stop_c = False
    order = list(pipes)
    for size in sorted(samples):
        sdf = samples[size]
        for trial in range(1, cfg.trials + 1):
            rot = order[(trial - 1) % len(order):] + order[:(trial - 1) % len(order)] if order else []
            for key in rot:
                if key == "C" and stop_c:
                    uncompleted.append({"pipeline": key, "sample_size": size, "trial": trial,
                                        "reason": "spend limit"})
                    continue
                if (key, int(size), trial) in done:
                    log(f"[{batch_id}] skip size={size} trial={trial} pipeline={key}: already completed (resume)")
                    continue
                # thermal guard only for pipelines that load the local GPU (C runs on provider hardware)
                temp_before = wait_for_cool_gpu(log=log) if key in ("A", "B") else None
                log(f"[{batch_id}] size={size} trial={trial}/{cfg.trials} pipeline={key}")
                rec = _run_once(pipes[key], key, sdf, size, trial, cfg, batch_id, ds_hash, dataset_identifier, hw,
                                deps, load_times[key], log, temp_before)
                records.append(rec)
                if rec["budget_hit"]:
                    stop_c = True
                    uncompleted.append({"pipeline": key, "sample_size": size, "trial": trial,
                                        "reason": "spend limit reached mid-run (partial)"})
                if size == primary_size and trial == 1 and not rec["budget_hit"]:
                    _promote_primary(rec, key, cfg.name)
    for p in pipes.values():
        if hasattr(p, "llm") and isinstance(p.llm, OllamaLLM):
            pass  # keep model warm for the UI; Ollama unloads after keep_alive
    summary = {"batch_id": batch_id, "config": cfg.name, "sizes": sorted(samples), "trials": cfg.trials,
               "pipelines_run": list(pipes), "pipelines_skipped": skipped, "load_times_s": load_times,
               "runs": len(records), "uncompleted": uncompleted, "hosted_spend_usd": round(guard.spent_usd, 4),
               "spend_limit_usd": cfg.spend_limit_usd, "dataset_hash": ds_hash, "finished_at": now_iso()}
    write_json(C.BENCH_DIR / f"summary_{batch_id}.json", summary)
    return summary


def completed_runs(config_name: str, ds_hash: str) -> set[tuple[str, int, int]]:
    """Completed (pipeline, sample_size, trial) for a config + dataset (budget-stopped runs excluded)."""
    out = set()
    for r in read_jsonl(C.RUNS_FILE):
        if r.get("config") == config_name and r.get("dataset_hash") == ds_hash and not r.get("budget_hit") \
                and not r.get("error"):
            out.add((r["pipeline"], int(r["sample_size"]), int(r["trial_number"])))
    return out


def wait_for_cool_gpu(max_c: float = 75.0, timeout_s: float = 900.0, log: Log = print) -> float | None:
    """Thermal guard: pause between runs until the GPU is below `max_c` (bounded wait).

    Added after the host laptop shut down mid-benchmark (GPU idled at 85 C). Waiting is outside
    every timed boundary, so it does not affect measured latency. Returns the start temperature.
    """
    from src.instrumentation import gpu_temperature_c

    t = gpu_temperature_c()
    if t is None or t < max_c:
        return t
    log(f"GPU at {t:.0f} C; cooling down before the next run (target < {max_c:.0f} C)")
    t0 = time.perf_counter()
    while t is not None and t >= max_c and time.perf_counter() - t0 < timeout_s:
        time.sleep(15)
        t = gpu_temperature_c()
    return t


def _run_once(pipe, key, sdf, size, trial, cfg, batch_id, ds_hash, ds_ident, hw, deps, load_s, log,
              temp_before=None) -> dict:
    run_id = f"{batch_id}-{key}-n{size}-t{trial}-{uuid.uuid4().hex[:6]}"
    timer = StageTimer()
    with ResourceMonitor(include_ollama=(key == "B")) as mon:
        t0 = time.perf_counter()
        try:
            res = pipe.run(sdf, timer, log)
            err = None
        except BudgetExceeded as exc:
            res, err = None, str(exc)
        total = time.perf_counter() - t0
    if res is None:
        res = {"predictions": pd.DataFrame(columns=["feedback_id", "sentiment_label", "confidence", "status"]),
               "assignments": pd.DataFrame(columns=["feedback_id", "theme_id"]), "themes": [], "theme_meta": {},
               "ledger": UsageLedger(), "budget_hit": True}
    preds = res["predictions"]
    ok = preds["sentiment_label"].notna()
    n_ok = int(ok.sum())
    ledger: UsageLedger = res["ledger"]
    ident = pipe.identifiers()
    write_csv(C.PREDICTIONS_DIR / f"{run_id}.csv", preds.merge(res["assignments"], on="feedback_id", how="left"))
    write_json(C.THEMES_DIR / f"{run_id}.json", {"themes": res["themes"], "meta": res["theme_meta"]})
    unassigned = float((res["assignments"]["theme_id"].isin(["unassigned", "not_run_budget"])).mean()) \
        if len(res["assignments"]) else None
    rec = {
        "run_id": run_id, "batch_id": batch_id, "timestamp": now_iso(), "config": cfg.name,
        "dataset_identifier": ds_ident, "dataset_hash": ds_hash, "application": "all (per-app themes)",
        "apps": sorted(sdf["product_id"].unique().tolist()), "sample_size": int(size), "random_seed": cfg.seed,
        "pipeline": key, "pipeline_name": C.PIPELINES[key], **ident, "hardware_configuration": hw,
        "dependency_versions": deps, "trial_number": trial, "model_loading_time": round(load_s, 3),
        "model_download_time": getattr(pipe, "download_seconds", None),
        "stage_timings": {k: round(v, 4) for k, v in timer.stages.items()},
        "total_processing_time": round(total, 4),
        "throughput": round(n_ok / total, 3) if total > 0 else None,
        "input_tokens": ledger.input_tokens, "output_tokens": ledger.output_tokens,
        "cache_read_tokens": ledger.cache_read_tokens, "cache_write_tokens": ledger.cache_write_tokens,
        "estimated_api_cost": round(ledger.cost_usd, 6), "memory_usage": mon.summary(),
        "prediction_count": n_ok, "failure_count": int(len(preds) - n_ok),
        "reliability": {"calls": ledger.calls, "failed_calls": ledger.failed_calls, "retries": ledger.retries,
                        "invalid_outputs": ledger.invalid_outputs, "unassigned_share": unassigned,
                        "completion_rate": round(n_ok / len(sdf), 4) if len(sdf) else None,
                        "status_counts": preds["status"].value_counts().to_dict()},
        "theme_summary": {"n_themes": len(res["themes"]), "per_app": res["theme_meta"]},
        "evaluation_metrics": {}, "budget_hit": bool(res["budget_hit"]), "error": err,
        "conditions": {"gpu_temp_c_before": temp_before, "gpu_temp_c_after": gpu_temperature_c()},
    }
    append_jsonl(C.RUNS_FILE, rec)
    log(f"  -> {key} n={size} t={trial}: {total:.1f}s, {rec['throughput']} rev/s, ${rec['estimated_api_cost']:.4f}")
    return rec


def _promote_primary(rec: dict, key: str, cfg_name: str) -> None:
    """The first trial at the largest sample size becomes the stored analytical result."""
    src_pred = C.PREDICTIONS_DIR / f"{rec['run_id']}.csv"
    src_theme = C.THEMES_DIR / f"{rec['run_id']}.json"
    tag = "primary" if cfg_name == "full" else f"primary_{cfg_name}"
    (C.PREDICTIONS_DIR / f"{tag}_{key}.csv").write_bytes(src_pred.read_bytes())
    (C.THEMES_DIR / f"{tag}_{key}.json").write_bytes(src_theme.read_bytes())
    write_json(C.BENCH_DIR / f"{tag}_{key}_meta.json", {"run_id": rec["run_id"], "sample_size": rec["sample_size"],
                                                        "timestamp": rec["timestamp"]})


# ---- loading saved results -------------------------------------------------------------
def load_runs() -> pd.DataFrame:
    rows = read_jsonl(C.RUNS_FILE)
    return pd.json_normalize(rows) if rows else pd.DataFrame()


def load_primary(tag: str = "primary") -> dict[str, dict]:
    """Return {pipeline: {"predictions": df, "assignments": df, "themes": list, "meta": dict}}."""
    out = {}
    for key in ("A", "B", "C"):
        pf = C.PREDICTIONS_DIR / f"{tag}_{key}.csv"
        tf = C.THEMES_DIR / f"{tag}_{key}.json"
        if not pf.exists():
            continue
        d = pd.read_csv(pf, dtype={"feedback_id": str})
        t = json.loads(tf.read_text(encoding="utf-8")) if tf.exists() else {"themes": [], "meta": {}}
        out[key] = {"predictions": d[["feedback_id", "sentiment_label", "confidence", "status"]],
                    "assignments": d[["feedback_id", "theme_id"]].fillna({"theme_id": "unassigned"}),
                    "themes": t.get("themes", []), "meta": t.get("meta", {})}
    return out
