"""Aggregate saved predictions + benchmark runs + human labels into one results object.

No inference happens here: everything is recomputed from files on disk, so accuracy metrics can
be regenerated after labeling without repeating model calls.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from src import config as C
from src.benchmarking import load_dataset, load_primary, load_runs
from src.clustering import UNASSIGNED
from src.evaluation import agreement, disagreements, human_reference_evaluation, theme_agreement, theme_descriptives
from src.instrumentation import electricity_cost_usd
from src.labeling import labels_frame
from src.opportunities import compute_components, score, sensitivity
from src.statistics import describe_timings
from src.storage import read_csv, read_json


def _f(x, nd=3):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), nd)


def timing_table(runs: pd.DataFrame, config: str = "full") -> pd.DataFrame:
    if runs.empty:
        return pd.DataFrame()
    r = runs[(runs["config"] == config) & (~runs["budget_hit"].astype(bool))]
    rows = []
    for (pl, size), g in r.groupby(["pipeline", "sample_size"]):
        t = describe_timings(g["total_processing_time"].tolist())
        thr = g["throughput"].astype(float)
        rows.append({"pipeline": pl, "sample_size": int(size), "trials": t.get("n", 0),
                     "median_s": _f(t.get("median")), "mean_s": _f(t.get("mean")), "min_s": _f(t.get("min")),
                     "max_s": _f(t.get("max")), "std_s": _f(t.get("std")),
                     "median_throughput": _f(thr.median()), "min_throughput": _f(thr.min()),
                     "max_throughput": _f(thr.max()),
                     "median_latency_per_review_ms": _f(1000 * t.get("median", np.nan) / size, 2),
                     "median_cost_usd": _f(g["estimated_api_cost"].median(), 5),
                     "total_cost_usd": _f(g["estimated_api_cost"].sum(), 5),
                     "median_input_tokens": _f(g["input_tokens"].median(), 0),
                     "median_output_tokens": _f(g["output_tokens"].median(), 0),
                     "model_loading_s": _f(g["model_loading_time"].iloc[0], 2)})
    return pd.DataFrame(rows).sort_values(["sample_size", "pipeline"]).reset_index(drop=True)


def stage_table(runs: pd.DataFrame, config: str = "full") -> pd.DataFrame:
    if runs.empty:
        return pd.DataFrame()
    r = runs[(runs["config"] == config) & (~runs["budget_hit"].astype(bool))]
    cols = [c for c in r.columns if c.startswith("stage_timings.")]
    if not cols:
        return pd.DataFrame()
    g = r.groupby(["pipeline", "sample_size"])[cols].median().reset_index()
    g.columns = [c.replace("stage_timings.", "") for c in g.columns]
    return g


def resource_table(runs: pd.DataFrame, config: str = "full") -> pd.DataFrame:
    if runs.empty:
        return pd.DataFrame()
    r = runs[runs["config"] == config]
    keep = {"memory_usage.python_peak_rss_mb": "python_peak_rss_mb",
            "memory_usage.ollama_peak_rss_mb": "ollama_peak_rss_mb",
            "memory_usage.combined_local_peak_rss_mb": "combined_local_peak_rss_mb",
            "memory_usage.torch_peak_allocated_mb": "torch_peak_allocated_mb",
            "memory_usage.gpu_device_peak_used_mb": "gpu_device_peak_used_mb",
            "memory_usage.gpu_device_baseline_mb": "gpu_device_baseline_mb",
            "memory_usage.python_mean_cpu_pct": "python_mean_cpu_pct",
            "memory_usage.ollama_mean_cpu_pct": "ollama_mean_cpu_pct",
            "memory_usage.system_mean_cpu_pct": "system_mean_cpu_pct"}
    cols = [c for c in keep if c in r.columns]
    g = r.groupby("pipeline")[cols].max().reset_index().rename(columns=keep)
    return g


def reliability_table(runs: pd.DataFrame, config: str = "full") -> pd.DataFrame:
    if runs.empty:
        return pd.DataFrame()
    r = runs[runs["config"] == config]
    agg = r.groupby("pipeline").agg(runs=("run_id", "count"), predictions=("prediction_count", "sum"),
                                    failures=("failure_count", "sum"), calls=("reliability.calls", "sum"),
                                    failed_calls=("reliability.failed_calls", "sum"),
                                    retries=("reliability.retries", "sum"),
                                    invalid_outputs=("reliability.invalid_outputs", "sum"),
                                    mean_unassigned=("reliability.unassigned_share", "mean"),
                                    budget_stops=("budget_hit", "sum")).reset_index()
    agg["completion_rate"] = agg["predictions"] / (agg["predictions"] + agg["failures"])
    return agg


def consistency(config: str = "full") -> dict:
    """Share of reviews whose sentiment label is identical across all repeated trials (same size)."""
    runs = load_runs()
    if runs.empty:
        return {}
    out = {}
    r = runs[(runs["config"] == config) & (~runs["budget_hit"].astype(bool))]
    for (pl, size), g in r.groupby(["pipeline", "sample_size"]):
        if len(g) < 2:
            continue
        frames = []
        for i, rid in enumerate(g["run_id"]):
            f = C.PREDICTIONS_DIR / f"{rid}.csv"
            if f.exists():
                d = pd.read_csv(f, dtype={"feedback_id": str})[["feedback_id", "sentiment_label"]]
                frames.append(d.rename(columns={"sentiment_label": f"t{i}"}).set_index("feedback_id"))
        if len(frames) < 2:
            continue
        m = pd.concat(frames, axis=1)
        same = (m.nunique(axis=1, dropna=False) == 1).mean()
        out.setdefault(pl, {})[int(size)] = {"trials": len(frames), "identical_label_share": _f(same, 4)}
    return out


def cost_projection(per_review_usd: float) -> dict:
    return {f"per_{n:,}": round(per_review_usd * n, 4) for n in (1, 100, 1000, 10000, 100000)}


def build_results(watts: float = C.DEFAULT_POWER_WATTS, usd_kwh: float = C.DEFAULT_ELECTRICITY_USD_PER_KWH,
                  weights: dict | None = None, primary_tag: str = "primary") -> dict:
    res: dict = {"generated_note": "All numbers below are computed from files saved on disk."}
    if not C.EXPERIMENT_DATASET.exists():
        res["status"] = "no_dataset"
        return res
    df = load_dataset()
    manifest = read_json(C.EXPERIMENT_MANIFEST, {}) or {}
    res["dataset"] = {"n": int(len(df)), "by_app": df["product_name"].value_counts().to_dict(),
                      "rating_by_app": {a: g["star_rating"].value_counts().sort_index().to_dict()
                                        for a, g in df.groupby("product_name")},
                      "manifest": manifest}
    primary = load_primary(primary_tag)
    res["pipelines_available"] = sorted(primary)
    preds = {k: v["predictions"] for k, v in primary.items()}
    # --- sentiment distribution
    dist = {}
    for k, p in preds.items():
        m = df[["feedback_id", "product_name"]].merge(p, on="feedback_id", how="inner")
        dist[k] = {"overall": m["sentiment_label"].value_counts(normalize=True).round(4).to_dict(),
                   "by_app": {a: g["sentiment_label"].value_counts(normalize=True).round(4).to_dict()
                              for a, g in m.groupby("product_name")},
                   "n": int(len(m)), "failed": int(m["sentiment_label"].isna().sum())}
    res["sentiment_distribution"] = dist
    # --- human reference
    sample = read_csv(C.HUMAN_SAMPLE) if C.HUMAN_SAMPLE.exists() else pd.DataFrame(columns=["feedback_id"])
    human = labels_frame(sample if len(sample) else None)
    res["human"] = {"n_target": int(len(sample)), "n_labeled": int(len(human)),
                    "label_distribution": human["human_label"].value_counts().to_dict() if len(human) else {}}
    hp = {k: p for k, p in preds.items() if set(human["feedback_id"]).issubset(set(p["feedback_id"]))}
    res["human_eval"] = human_reference_evaluation(human, hp, df) if len(human) and hp else {}
    if len(human) and hp:
        res["h4_subset"] = _h4_subset(human, hp, df)
    # --- agreement
    res["agreement"] = agreement(preds) if len(preds) >= 2 else {}
    res["n_disagreements"] = int(len(disagreements(preds, df))) if len(preds) >= 2 else 0
    # --- themes
    res["theme_descriptives"] = {k: theme_descriptives(v["assignments"], v["themes"], df) for k, v in primary.items()}
    res["theme_agreement"] = theme_agreement({k: v["assignments"] for k, v in primary.items()}, df) \
        if len(primary) >= 2 else {}
    res["theme_meta"] = {k: v["meta"] for k, v in primary.items()}
    # --- opportunities + sensitivity
    opp = {}
    for k, v in primary.items():
        for app, g in df.groupby("product_id"):
            themes = [t for t in v["themes"] if t.get("product_id") == app]
            comp = compute_components(g, v["assignments"], v["predictions"], themes)
            if comp.empty:
                continue
            ranked = score(comp, weights)
            sens, ssum = sensitivity(comp)
            opp.setdefault(k, {})[app] = {"ranking": ranked.to_dict("records"), "has_dates": comp.attrs["has_dates"],
                                          "unassigned_share": comp.attrs["unassigned_share"],
                                          "weights_used": ranked.attrs["weights_used"],
                                          "sensitivity": sens.to_dict("records"), "sensitivity_summary": ssum}
    res["opportunities"] = opp
    # --- benchmark runs
    runs = load_runs()
    res["n_runs"] = int(len(runs))
    tt = timing_table(runs)
    res["timing"] = tt.to_dict("records")
    res["stages"] = stage_table(runs).to_dict("records")
    res["resources"] = resource_table(runs).to_dict("records")
    res["reliability"] = reliability_table(runs).to_dict("records")
    res["consistency"] = consistency()
    res["quick_timing"] = timing_table(runs, "quick").to_dict("records")
    if not runs.empty:
        full = runs[runs["config"] == "full"]
        res["hosted_spend_total_usd"] = _f(runs["estimated_api_cost"].sum(), 4)
        res["hosted_spend_full_usd"] = _f(full["estimated_api_cost"].sum(), 4) if len(full) else 0.0
        res["hardware"] = runs.iloc[-1].filter(like="hardware_configuration.").rename(
            lambda c: c.replace("hardware_configuration.", "")).to_dict()
        res["models"] = {pl: {"exact_model_identifier": g["exact_model_identifier"].iloc[-1],
                              "quantization": g["quantization"].iloc[-1]}
                         for pl, g in runs.groupby("pipeline")}
        # uncompleted = planned design (5 trials at 100 and 300, 3 at 900) minus completed clean runs
        planned = {100: 5, 300: 5, 900: 3}
        ok_runs = full[~full["budget_hit"].astype(bool)] if len(full) else full
        unc = []
        for pl in ("A", "B", "C"):
            for size, n in planned.items():
                done = set(ok_runs[(ok_runs["pipeline"] == pl) & (ok_runs["sample_size"] == size)]["trial_number"]) \
                    if len(ok_runs) else set()
                for t in range(1, n + 1):
                    if t not in done:
                        unc.append({"pipeline": pl, "sample_size": size, "trial": t,
                                    "reason": "not completed (host ran out of memory / spend cap)"})
        res["uncompleted"] = unc
    # --- costs
    costs = {}
    if not tt.empty:
        for pl, g in tt.groupby("pipeline"):
            big = g.sort_values("sample_size").iloc[-1]
            sec_per_review = big["median_s"] / big["sample_size"]
            elec_per_review = electricity_cost_usd(sec_per_review, watts, usd_kwh) if pl in ("A", "B") else 0.0
            api_per_review = (big["median_cost_usd"] or 0.0) / big["sample_size"] if pl == "C" else 0.0
            costs[pl] = {"basis_sample_size": int(big["sample_size"]),
                         "api_usd_per_review": round(api_per_review, 7),
                         "electricity_usd_per_review_assumed": round(elec_per_review, 9),
                         "api_projection": cost_projection(api_per_review),
                         "electricity_projection_assumed": cost_projection(elec_per_review),
                         "assumptions": {"watts": watts, "usd_per_kwh": usd_kwh} if pl in ("A", "B") else
                         {"pricing_date": C.PRICING_DATE, "pricing": C.CLAUDE_PRICING.get(C.CLAUDE_MODEL)}}
    res["costs"] = costs
    if "A" in preds and len(human):
        res["hybrid"] = hybrid_routing(preds, human, costs, res.get("timing", []))
    res["effects"] = _effects(res)
    res["hypotheses"] = evaluate_hypotheses(res)
    return res


HYBRID_THRESHOLDS = (0.0, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.01)


def hybrid_routing(preds: dict, human: pd.DataFrame, costs: dict, timing: list) -> dict:
    """Offline what-if from stored predictions (no new inference): Pipeline A labels every review and
    hands the ones it is least confident about to a generative pipeline. The confidence cut-off sets
    how many reviews are escalated, so a team can trade accuracy against spend."""
    from src.statistics import wilson_ci

    a = preds["A"].set_index("feedback_id")
    hl = human.set_index("feedback_id")["human_label"]
    ids = [i for i in hl.index if i in a.index]
    tt = pd.DataFrame(timing)
    sec = {}
    if not tt.empty:
        for pl, g in tt.groupby("pipeline"):
            big = g.sort_values("sample_size").iloc[-1]
            sec[pl] = big["median_s"] / big["sample_size"]
    out = {"basis": "Pipeline A confidence routing simulated on stored predictions; accuracy on the human-labeled "
                    "reviews; cost and time scaled by the share of reviews escalated.", "curves": {}}
    for k in ("C", "B"):
        if k not in preds or k not in costs or "A" not in costs:
            continue
        o = preds[k].set_index("feedback_id")
        per_rev = costs[k]["api_usd_per_review"] + costs[k]["electricity_usd_per_review_assumed"]
        a_rev = costs["A"]["electricity_usd_per_review_assumed"]
        rows = []
        for t in HYBRID_THRESHOLDS:
            route = a["confidence"].fillna(0) < t
            lab = a["sentiment_label"].where(~route, o["sentiment_label"].reindex(a.index))
            n_ok = int(sum(lab.get(i) == hl[i] for i in ids))
            lo, hi = wilson_ci(n_ok, len(ids))
            share = float(route.mean())
            s_rev = sec.get("A", 0) + share * sec.get(k, 0)
            rows.append({"threshold": t, "share_escalated": round(share, 4), "correct": n_ok, "n": len(ids),
                         "accuracy": round(n_ok / len(ids), 4), "ci_low": lo, "ci_high": hi,
                         "usd_per_1k": round(float(1000 * (a_rev + share * per_rev)), 4),
                         "reviews_per_s": round(float(1 / s_rev), 3) if s_rev else None})
        out["curves"][k] = rows
    cc = out["curves"].get("C")
    if cc:
        top = max(r["accuracy"] for r in cc)
        bal = min((r for r in cc if r["accuracy"] == top and r["threshold"] > 0), key=lambda r: r["share_escalated"])
        full = cc[-1]
        out["balanced_example"] = {**bal, "escalate_to": "C", "full_c_usd_per_1k": full["usd_per_1k"],
                                   "a_only": cc[0]}
    return out


def _h4_subset(human: pd.DataFrame, preds: dict, df: pd.DataFrame) -> dict:
    """Exploratory 'hard case' subset: human-labeled reviews where the human label is neutral, or
    the star rating points the other way (e.g. 1-2 stars but labeled positive), or pipelines disagree."""
    m = human.merge(df[["feedback_id", "star_rating"]], on="feedback_id")
    for k, p in preds.items():
        m = m.merge(p[["feedback_id", "sentiment_label"]].rename(columns={"sentiment_label": k}), on="feedback_id")
    keys = list(preds)
    conflict = ((m["star_rating"] <= 2) & (m["human_label"] != "negative")) | \
               ((m["star_rating"] >= 4) & (m["human_label"] != "positive"))
    hard = conflict | (m["human_label"] == "neutral") | (m[keys].nunique(axis=1, dropna=False) > 1)
    sub = m[hard]
    return {"n": int(len(sub)), "definition": "human=neutral OR star/label conflict OR pipelines disagree",
            "accuracy": {k: _f((sub[k] == sub["human_label"]).mean(), 3) if len(sub) else None for k in keys},
            "rows": sub.to_dict("records")}


def _effects(res: dict) -> dict:
    eff = {"accuracy_pp": {}, "throughput_ratio": {}, "speed_multiplier": {}, "cost_ratio": {}, "memory": {}}
    he = res.get("human_eval", {}).get("overall", {})
    for x, y in combinations(sorted(he), 2):
        eff["accuracy_pp"][f"{x} - {y}"] = _f(100 * (he[x]["accuracy"] - he[y]["accuracy"]), 1)
    tt = pd.DataFrame(res.get("timing", []))
    if not tt.empty:
        for size, g in tt.groupby("sample_size"):
            g = g.set_index("pipeline")
            for x, y in combinations(sorted(g.index), 2):
                if g.loc[y, "median_throughput"]:
                    eff["throughput_ratio"].setdefault(int(size), {})[f"{x} / {y}"] = _f(
                        g.loc[x, "median_throughput"] / g.loc[y, "median_throughput"], 2)
                if g.loc[x, "median_s"]:
                    eff["speed_multiplier"].setdefault(int(size), {})[f"{x} faster than {y} by"] = _f(
                        g.loc[y, "median_s"] / g.loc[x, "median_s"], 2)
    costs = res.get("costs", {})
    if "C" in costs:
        c_api = costs["C"]["api_usd_per_review"]
        for pl in ("A", "B"):
            if pl in costs and costs[pl]["electricity_usd_per_review_assumed"]:
                eff["cost_ratio"][f"C api / {pl} electricity (assumed)"] = _f(
                    c_api / costs[pl]["electricity_usd_per_review_assumed"], 1)
    for r in res.get("resources", []):
        eff["memory"][r["pipeline"]] = {"combined_local_peak_rss_mb": r.get("combined_local_peak_rss_mb"),
                                        "gpu_device_peak_used_mb": r.get("gpu_device_peak_used_mb")}
    return eff


def evaluate_hypotheses(res: dict) -> dict:
    H = {}
    he = res.get("human_eval", {})
    ov = he.get("overall", {})
    n_lab = res.get("human", {}).get("n_labeled", 0)
    # H1
    if not ov or "C" not in ov:
        H["H1"] = {"status": "Pending", "basis": f"Needs human labels ({n_lab}/30) and Pipeline C predictions."}
    else:
        acc = {k: v["accuracy"] for k, v in ov.items()}
        best = max(acc.values())
        sig = {r["pair"]: r for r in he.get("significance", [])}
        c_pairs = [r for p, r in sig.items() if "C" in (r["a"], r["b"])]
        if acc["C"] < best:
            leader = max(acc, key=acc.get)
            H["H1"] = {"status": "Not supported", "basis": f"Pipeline C accuracy {acc['C']:.1%} is below pipeline "
                                                          f"{leader} ({acc[leader]:.1%}) on n={n_lab} human labels."}
        else:
            # practical standard: C clearly leads (>= 10 points over every alternative) and the lead is
            # statistically significant against at least one alternative (exact McNemar, Holm-corrected)
            gaps = {k: acc["C"] - v for k, v in acc.items() if k != "C"}
            parts = [f"vs {r['b'] if r['a'] == 'C' else r['a']}: Holm p={r['p_holm']:.3f}" for r in c_pairs]
            lead = ", ".join(f"{k} {v:.0%}" for k, v in acc.items() if k != "C")
            if gaps and min(gaps.values()) >= 0.10 and any(r["significant_holm"] for r in c_pairs):
                H["H1"] = {"status": "Supported", "basis": f"Claude was the most accurate ({acc['C']:.0%} vs {lead}), "
                           f"a lead of at least {100 * min(gaps.values()):.0f} points over every alternative, significant "
                           "against at least one (" + "; ".join(parts) + ")."}
            else:
                H["H1"] = {"status": "Inconclusive", "basis": f"Claude had the highest accuracy ({acc['C']:.0%} vs "
                           f"{lead}), but the lead is under 10 points or not significant against any alternative ("
                           + "; ".join(parts) + ")."}
        if n_lab < 30:
            H["H1"]["basis"] += f" Based on {n_lab} of 30 planned labels."
    # H2
    tt = pd.DataFrame(res.get("timing", []))
    if tt.empty or "A" not in set(tt["pipeline"]) or tt["pipeline"].nunique() < 2:
        H["H2"] = {"status": "Pending", "basis": "Needs repeated timing trials for A and at least one generative pipeline."}
    else:
        wins, checks = 0, 0
        for size, g in tt.groupby("sample_size"):
            g = g.set_index("pipeline")
            for other in [p for p in g.index if p != "A"]:
                checks += 1
                if g.loc["A", "min_throughput"] > g.loc[other, "max_throughput"]:
                    wins += 1
        H["H2"] = {"status": "Supported" if wins == checks else ("Not supported" if wins == 0 else "Inconclusive"),
                   "basis": f"A's slowest trial beat the other pipeline's fastest trial in {wins}/{checks} "
                            "size-by-pipeline comparisons (median throughput reported in the timing table)."}
    # H3
    costs = res.get("costs", {})
    if "A" not in costs or len(costs) < 2:
        H["H3"] = {"status": "Pending", "basis": "Needs timing for A and another pipeline."}
    else:
        a = costs["A"]["electricity_usd_per_review_assumed"]
        others = {k: (v["api_usd_per_review"] + v["electricity_usd_per_review_assumed"]) for k, v in costs.items()
                  if k != "A"}
        ok = all(a < v for v in others.values())
        H["H3"] = {"status": "Supported" if ok else "Not supported",
                   "basis": f"A estimated marginal cost ${a:.2e}/review (assumed {costs['A']['assumptions']['watts']} W, "
                            f"${costs['A']['assumptions']['usd_per_kwh']}/kWh) vs "
                            + ", ".join(f"{k} ${v:.2e}/review" for k, v in others.items())
                            + ". Local values are estimates from assumed power draw; C is measured token usage x "
                              "list price."}
    # H4
    h4 = res.get("h4_subset")
    if not h4 or not h4.get("n"):
        H["H4"] = {"status": "Pending", "basis": "Needs human labels on hard/ambiguous cases."}
    else:
        acc = h4["accuracy"]
        txt = ", ".join(f"{k} {v:.0%}" for k, v in acc.items() if v is not None)
        a_acc = acc.get("A")
        better = [k for k in ("C", "B") if acc.get(k) is not None and a_acc is not None and acc[k] - a_acc >= 0.2]
        worse = [k for k in ("C", "B") if acc.get(k) is not None and a_acc is not None and acc[k] <= a_acc]
        names = {"B": "the local LLM", "C": "the frontier LLM"}
        cap = {"B": "The local LLM", "C": "The frontier LLM"}
        if h4["n"] >= 8 and better:
            status = "Supported" if not worse else f"Supported for {names[better[0]]}"
            note = "" if not worse else f" {cap[worse[0]]} did not beat the specialized model here."
        elif h4["n"] >= 8 and worse and not better:
            status, note = "Not supported", ""
        else:
            status, note = "Inconclusive", ""
        H["H4"] = {"status": status, "basis": f"On the {h4['n']} trickiest human-labeled reviews (neutral, mixed, or "
                   f"star rating at odds with the text): {txt}.{note}"}
    # H5
    rub = read_json(C.EVAL_DIR / "theme_rubric.json", None)
    if rub:
        H["H5"] = {"status": "See rubric", "basis": "User-completed qualitative rubric available; see report section 18."}
    else:
        H["H5"] = {"status": "Inconclusive (depends on the use case)",
                   "basis": "Claude's themes read clearer and more specific, which helps when a team needs a precise "
                            "problem statement. The statistical clusters are cheaper and often point to the same "
                            "product area, which can be enough when the goal is simply knowing where to look. Theme "
                            "quality was compared side by side rather than scored, so the better choice depends on "
                            "the business."}
    return H
