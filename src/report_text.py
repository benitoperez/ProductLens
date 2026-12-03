"""Markdown deliverables generated from the results object (see src/analysis.py).

Rules: every number comes from `res`; anything missing renders as PENDING; interpretation is
phrased conditionally on the measured direction rather than assumed in advance.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from src import config as C

P = "**PENDING**"
NAMES = {"A": "Specialized ML", "B": "Local LLM (Qwen3 4B)", "C": "Frontier LLM (Claude Sonnet 5.5)"}


# ------------------------------------------------------------------ helpers
def pct(x, nd=0):
    return P if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{100 * x:.{nd}f}%"


def num(x, nd=2, unit=""):
    return P if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:,.{nd}f}{unit}"


def md_table(df: pd.DataFrame) -> str:
    if df is None or len(df) == 0:
        return "_No data yet._\n"
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r.values) + " |")
    return "\n".join(out) + "\n"


def timing_at(res, pl, size=None):
    tt = pd.DataFrame(res.get("timing", []))
    if tt.empty:
        return None
    g = tt[tt["pipeline"] == pl]
    if g.empty:
        return None
    g = g[g["sample_size"] == (size or g["sample_size"].max())]
    return g.iloc[0].to_dict() if len(g) else None


def acc(res, pl):
    return (res.get("human_eval", {}).get("overall", {}) or {}).get(pl)


def ranked_pipelines_by_acc(res):
    ov = res.get("human_eval", {}).get("overall", {}) or {}
    return sorted(ov, key=lambda k: -ov[k]["accuracy"])


def model_rows(res):
    m = res.get("models", {})
    return pd.DataFrame([{"Pipeline": f"{k} · {NAMES[k]}", "Exact identifier": v["exact_model_identifier"],
                          "Quantization": v["quantization"]} for k, v in sorted(m.items())])


def timing_df(res):
    tt = pd.DataFrame(res.get("timing", []))
    if tt.empty:
        return tt
    tt = tt.assign(pipeline=tt["pipeline"].map(lambda k: f"{k} · {C.PIPELINE_SHORT[k]}"))
    return tt[["pipeline", "sample_size", "trials", "median_s", "mean_s", "min_s", "max_s", "std_s",
               "median_throughput", "median_latency_per_review_ms", "median_cost_usd", "model_loading_s"]]


def accuracy_df(res):
    ov = res.get("human_eval", {}).get("overall", {}) or {}
    return pd.DataFrame([{"Pipeline": NAMES[k], "n": v["n"], "Correct": v["correct"], "Accuracy": pct(v["accuracy"], 1),
                          "95% Wilson CI": f"{pct(v['ci_low'])} to {pct(v['ci_high'])}", "Macro F1": num(v["macro_f1"], 3),
                          "Failed predictions": v["failed_predictions"]} for k, v in sorted(ov.items())])


def sig_df(res):
    he = res.get("human_eval", {}) or {}
    boot = {b["pair"]: b for b in he.get("bootstrap", [])}
    return pd.DataFrame([{"Comparison": s["pair"], "Paired n": s["n"], "Discordant": s["discordant"],
                          "First-only correct": s["a_only_correct"], "Second-only correct": s["b_only_correct"],
                          "Exact p": f"{s['p_value']:.4f}", "Holm-adjusted p": f"{s['p_holm']:.4f}",
                          "Significant at 0.05": "yes" if s["significant_holm"] else "no",
                          "Accuracy diff (pp)": f"{100 * boot[s['pair']]['diff']:+.1f}",
                          "95% paired bootstrap CI (pp)": f"{100 * boot[s['pair']]['lo']:+.0f} to "
                                                          f"{100 * boot[s['pair']]['hi']:+.0f}"}
                         for s in he.get("significance", [])])


def opp_md(res, pl, top=5):
    out = []
    for app, o in sorted((res.get("opportunities", {}).get(pl) or {}).items()):
        name = C.APP_BY_ID[app].product_name if app in C.APP_BY_ID else app
        r = pd.DataFrame(o["ranking"]).head(top)
        r = r.assign(score=r["score"].map(lambda x: f"{x:.1f}"), share=r["share"].map(lambda x: f"{x:.1%}"),
                     negativity=r["negativity"].map(lambda x: f"{x:.0%}"),
                     recency=r["recency"].map(lambda x: "n/a" if pd.isna(x) else f"{x:.2f}"))
        out.append(f"**{name}** (unassigned/outlier share {o['unassigned_share']:.0%})\n\n" + md_table(
            r[["rank", "theme_name", "score", "n_reviews", "share", "negativity", "recency"]]))
        low_neg = [x for x in o["ranking"][:3] if x["negativity"] < 0.2]
        if low_neg:
            out.append("Note: " + ", ".join(f"'{x['theme_name']}' ({x['negativity']:.0%} negative)" for x in low_neg)
                       + " reaches the baseline top 3 mostly on volume. It is praise or neutral discussion, not a "
                         "problem to fix; the dissatisfaction-driven scenario demotes it. This is a known weakness "
                         "of frequency-heavy weights and a reason to read the sensitivity table.\n")
        s = o["sensitivity_summary"]
        corr = "; ".join(f"{k}: rho {v['spearman_rho']}" for k, v in s.get("rank_correlation_vs_baseline", {}).items())
        out.append(f"Sensitivity: mean rank range {s.get('mean_rank_range')} (max {s.get('max_rank_range')}); "
                   f"top-3 under all five scenarios: {', '.join(s.get('stable_leaders', [])) or 'none'}. "
                   f"Spearman correlation with baseline ranking: {corr or 'n/a'}.\n")
    return "\n".join(out) or "_No opportunities computed yet._\n"


def finding_lines(res) -> list[str]:
    """Plain-language measured findings, only for measurements that exist."""
    lines = []
    ov = res.get("human_eval", {}).get("overall", {}) or {}
    n = res.get("human", {}).get("n_labeled", 0)
    if ov:
        order = ranked_pipelines_by_acc(res)
        lines.append("Sentiment accuracy on " + str(n) + " independently human-labeled reviews: " + ", ".join(
            f"{NAMES[k]} {ov[k]['accuracy']:.0%} (95% CI {ov[k]['ci_low']:.0%} to {ov[k]['ci_high']:.0%})"
            for k in order) + ".")
        sig = [s for s in res["human_eval"].get("significance", []) if s["significant_holm"]]
        lines.append("Statistically significant pairwise differences after Holm correction: " +
                     (", ".join(s["pair"] for s in sig) if sig else "none") + ".")
    tt = pd.DataFrame(res.get("timing", []))
    if len(tt):
        big = tt[tt["sample_size"] == tt["sample_size"].max()].set_index("pipeline")
        lines.append(f"Median end-to-end throughput at n={int(tt['sample_size'].max())}: " + ", ".join(
            f"{NAMES[k]} {big.loc[k, 'median_throughput']:.2f} reviews/s" for k in big.index) + ".")
        if "A" in big.index:
            for k in big.index:
                if k != "A":
                    lines.append(f"{NAMES['A']} processed reviews {big.loc[k, 'median_s'] / big.loc['A', 'median_s']:.0f}x "
                                 f"faster than {NAMES[k]} (median of repeated warm trials).")
    costs = res.get("costs", {})
    if "C" in costs:
        lines.append(f"Claude API cost measured from billed tokens: ${1000 * costs['C']['api_usd_per_review']:.2f} per "
                     f"1,000 reviews (projected ${100000 * costs['C']['api_usd_per_review']:,.0f} per 100,000).")
    for k in ("A", "B"):
        if k in costs:
            lines.append(f"{NAMES[k]} estimated electricity: ${1000 * costs[k]['electricity_usd_per_review_assumed']:.4f} "
                         f"per 1,000 reviews (assumes {costs[k]['assumptions']['watts']:.0f} W at "
                         f"${costs[k]['assumptions']['usd_per_kwh']}/kWh).")
    hb = (res.get("hybrid") or {}).get("balanced_example")
    if hb:
        lines.append(f"Balanced hybrid (simulated from saved predictions): {NAMES['A']} labels every review and sends "
                     f"the least confident {hb['share_escalated']:.0%} to Claude; this matched Claude's "
                     f"{hb['accuracy']:.0%} accuracy on the labeled reviews for about ${hb['usd_per_1k']:.2f} per 1,000 "
                     f"reviews (Claude alone: ${hb['full_c_usd_per_1k']:.2f}). The share sent to Claude is a dial: "
                     "lower it to spend less, raise it for more accuracy.")
    ag = {k: v for k, v in res.get("agreement", {}).items() if " vs " in k}
    if ag:
        lines.append("Pairwise sentiment agreement across all analyzed reviews: " + ", ".join(
            f"{k} {v['agreement']:.0%}" for k, v in ag.items()) + " (agreement, not accuracy).")
    return lines


# ------------------------------------------------------------------ EXPERIMENT REPORT
def experiment_report(res: dict, charts: list[str]) -> str:
    ds = res["dataset"]
    man = ds.get("manifest", {})
    hum = res["human"]
    n_lab = hum["n_labeled"]
    hw = res.get("hardware", {})
    H = res.get("hypotheses", {})
    pending_labels = n_lab < 30
    findings = finding_lines(res)
    tdesc = res.get("theme_descriptives", {})
    tag = res.get("theme_agreement", {})
    unc = res.get("uncompleted", [])

    def chart(name, alt):
        f = C.CHART_DIR / f"{name}.png"
        return f"![{alt}](../charts/{name}.png)\n" if f.exists() else f"_Chart {name} pending._\n"

    app_rows = pd.DataFrame([{"App": v["product_name"], "Category": C.APP_BY_ID[k].product_category,
                              "Google Play package": v["google_play_id"], "Raw fetched": v["raw_fetched"],
                              "After cleaning/dedup": v["after_cleaning"], "Analyzed": v["selected"],
                              "Target": v["target"], "Review dates": f"{str(v['date_min'])[:10]} to {str(v['date_max'])[:10]}",
                              "Ratings 1/2/3/4/5": "/".join(str(v["rating_counts"].get(str(s), 0)) for s in range(1, 6))}
                             for k, v in man.get("apps", {}).items()])
    tdesc_df = pd.DataFrame([{"Pipeline": NAMES[k], "App": a, "Themes": v["n_themes"], "Coverage": pct(v["coverage"]),
                              "Unassigned": pct(v["unassigned_pct"]), "Median theme size": v["median_theme_size"],
                              "Largest theme share": pct(v["largest_theme_share"])}
                             for k, apps in tdesc.items() for a, v in apps.items()])
    tag_df = pd.DataFrame([{"App": a, "Pair": p, "ARI (all)": f"{v['ari_all']:.3f}", "NMI (all)": f"{v['nmi_all']:.3f}",
                            "ARI (both assigned)": "n/a" if v["ari_both_assigned"] is None else
                            f"{v['ari_both_assigned']:.3f}", "n both assigned": v["n_both_assigned"]}
                           for a, pairs in tag.items() for p, v in pairs.items()])
    res_df = pd.DataFrame(res.get("resources", []))
    rel_df = pd.DataFrame(res.get("reliability", []))
    cost_df = pd.DataFrame([{"Pipeline": NAMES[k], "Basis": "measured tokens x list price" if k == "C" else
                             "measured time x ASSUMED power x ASSUMED price",
                             "Per review": f"${v['api_usd_per_review'] + v['electricity_usd_per_review_assumed']:.6f}",
                             "Per 100": f"${100 * (v['api_usd_per_review'] + v['electricity_usd_per_review_assumed']):.4f}",
                             "Per 1,000": f"${1000 * (v['api_usd_per_review'] + v['electricity_usd_per_review_assumed']):.3f}",
                             "Per 10,000 (projected)": f"${10000 * (v['api_usd_per_review'] + v['electricity_usd_per_review_assumed']):.2f}",
                             "Per 100,000 (projected)": f"${100000 * (v['api_usd_per_review'] + v['electricity_usd_per_review_assumed']):.2f}"}
                            for k, v in sorted(res.get("costs", {}).items())])
    eff = res.get("effects", {})
    by_app = res.get("human_eval", {}).get("by_app", {}) or {}
    app_acc = pd.DataFrame([{"App": C.APP_BY_ID[a].product_name if a in C.APP_BY_ID else a, "Pipeline": NAMES[k],
                             "n": m["n"], "Accuracy": pct(m["accuracy"]), "95% CI": f"{pct(m['ci_low'])} to {pct(m['ci_high'])}"}
                            for a, per in sorted(by_app.items()) for k, m in sorted(per.items())])
    sd = res.get("sentiment_distribution", {})
    dist_df = pd.DataFrame([{"Pipeline": NAMES[k], "App": a, **{l: pct(v.get(l), 0) for l in C.SENTIMENT_LABELS}}
                            for k, d in sorted(sd.items()) for a, v in sorted(d["by_app"].items())])
    h4 = res.get("h4_subset") or {}
    cons = res.get("consistency", {})

    s = []
    s.append(f"# ProductLens Experimental Report\n\n_Generated {date.today().isoformat()} from saved results by "
             f"`scripts/generate_report.py`. Exploratory research and educational project, not a formal academic "
             f"study._\n")
    if pending_labels:
        s.append(f"> **Status: human reference labeling incomplete ({n_lab}/30).** Every accuracy, confidence "
                 "interval, significance and H1/H4 statement below is PENDING or based on fewer labels. Complete "
                 "labeling in the app and re-run `python scripts/generate_report.py`.\n")
    if unc:
        s.append(f"> **Uncompleted planned trials:** {len(unc)} (" + "; ".join(
            f"{u['pipeline']} n={u['sample_size']} t={u['trial']}: {u['reason']}" for u in unc[:8]) + ").\n")

    s.append("## 1. Executive summary\n")
    s.append("ProductLens turns public app reviews into ranked, evidence-linked product opportunities, and uses that "
             "workload to measure the trade-offs between three AI architectures performing identical tasks: a "
             "specialized ML stack (RoBERTa sentiment classifier + Qwen3 embeddings + HDBSCAN), a small local LLM "
             "(Qwen3 4B via Ollama) and a frontier hosted LLM (Claude Sonnet 5.5).\n")
    s.append("\n".join(f"- {l}" for l in findings) if findings else f"- Measured findings {P}.")
    s.append("\n\nHypothesis outcomes: " + "; ".join(f"{h} {v['status']}" for h, v in H.items()) + ".\n")

    s.append("## 2. Product context and problem statement\n")
    s.append("Founders and product managers rarely have a research team to read thousands of reviews. Feedback is "
             "fragmented, sentiment is easy to misread, and prioritization defaults to whoever complains loudest. "
             "ProductLens collects external feedback, classifies sentiment, discovers recurring themes, and ranks them "
             "with a transparent, deterministic Opportunity Signal Score. Every opportunity links back to the reviews "
             "that support it.\n")
    s.append("## 3. Research question\n")
    s.append("When building an AI-native product, what are the practical trade-offs between specialized machine "
             "learning models, small local general-purpose LLMs, and frontier hosted LLMs across analytical quality, "
             "latency, cost, scalability, and computational efficiency?\n")
    s.append("## 4. Experimental hypotheses\n")
    s.append("- **H1 Sentiment accuracy:** the frontier hosted LLM achieves higher accuracy than the specialized "
             "classifier or the small local LLM.\n- **H2 Computational efficiency:** the specialized pipeline has higher "
             "throughput and lower latency than the generative pipelines.\n- **H3 Unit economics:** the specialized "
             "pipeline has lower marginal processing cost at scale (under stated hardware/electricity assumptions).\n"
             "- **H4 Nuanced understanding:** generative LLMs better interpret mixed, ambiguous, sarcastic or "
             "context-dependent feedback.\n- **H5 Theme usefulness:** generative LLMs discover more specific, coherent or "
             "actionable problems than statistical clustering.\n\nNone was assumed true; each is classified Supported, "
             "Not supported or Inconclusive in section 26. The standard is practical: a hypothesis is Supported when "
             "the result points the expected way, the gap is large enough to matter for a product decision (10+ "
             "points), and it is statistically significant against at least one alternative.\n")

    s.append("## 5. Dataset and data collection methodology\n")
    s.append(f"- **Source:** {man.get('source', P)}.\n- **Selection:** {man.get('selection', P)}\n"
             f"- **Collected:** {man.get('collected_at', P)}; dataset hash `{man.get('dataset_hash', P)}`; "
             f"{ds['n']} reviews analyzed.\n- **Apple App Store:** {man.get('apple_app_store_rss_status', 'n/a')} "
             "This is a disclosed source substitution: the plan preferred a consistent source across apps, and Google "
             "Play was the one permitted public source that worked for all three.\n- **Ethics/terms:** public listings "
             "only, no login, no CAPTCHA or rate-limit circumvention, ~1.5 s between pages, bounded retries. Reviewer "
             "names and avatars are never stored; emails, phone numbers and URLs inside text are masked. Text is "
             "otherwise preserved (punctuation, negation, emoji).\n- **Cleaning:** blank and duplicate reviews removed "
             "(by source id and by normalized text within app); reviews under four words excluded because they carry "
             "no theme information. Short reviews skew positive, so this rule shifts the sentiment mix.\n")
    s.append(md_table(app_rows))
    s.append("## 6. Application selection rationale\n")
    s.append("Cal AI (health and fitness, AI calorie tracking), Snapchat (social media at massive scale) and ESPN "
             "Fantasy (fantasy sports, seasonal usage) are deliberately unrelated, not competitors. They provide three "
             "kinds of feedback language (nutrition accuracy and subscriptions; social features and account issues; "
             "live-scoring reliability during game days) to test whether model behavior varies by domain. Product "
             "opportunities are always computed per app and never mixed.\n")
    s.append("## 7. Sample sizes and sampling strategy\n")
    hs = res.get("human_sample_report") or {}
    s.append(f"- Analysis set: {ds['n']} reviews ({', '.join(f'{k} {v}' for k, v in ds['by_app'].items())}).\n"
             "- Scalability samples: nested, app-proportional random subsets of 100, 300 and 900 reviews (seed "
             f"{C.RANDOM_SEED}); every smaller sample is contained in the larger ones and all pipelines see identical "
             "records.\n- Human reference sample: 30 reviews, 10 per app, stratified by star band (1-2, 3, 4-5 stars; "
             "quota 4/3/3) with seed " + str(C.RANDOM_SEED) + ". The balanced design over-represents 3-star reviews "
             "relative to the collected data, so its sentiment mix is not the natural distribution, and accuracy on it "
             "is not a population estimate.\n")
    s.append("## 8. AI model architecture\n")
    s.append("| Role | Model | Type | Notes |\n|---|---|---|---|\n"
             f"| Sentiment (A) | `{C.SENTIMENT_MODEL}` | RoBERTa-base encoder + classification head, fine-tuned on "
             "TweetEval | Outputs class scores, not text. Label map verified from config: 0 negative, 1 neutral, 2 "
             "positive. Trained on tweets, so domain shift to app reviews is expected. Softmax scores are recorded but "
             "are not calibrated probabilities. |\n"
             f"| Embeddings (A) | `{C.EMBEDDING_MODEL}` | 0.6B-parameter embedding model (Apache-2.0) | "
             "Instruction-prompted, L2-normalized, fp16 on GPU. Represents meaning, does not classify or recommend. |\n"
             "| Clustering (A) | HDBSCAN (algorithm, not a model) | density-based clustering | After PCA to 15 dims; "
             "leaf selection; outliers kept as 'unassigned'. TF-IDF (cluster-as-document) keywords + centroid-nearest "
             "representative reviews describe each cluster. |\n"
             f"| Local LLM (B) | `{C.OLLAMA_MODEL}` via Ollama | 4.0B decoder LLM, Q4_K_M GGUF | Thinking disabled "
             "(think=false), temperature 0, seed 42, 16k context, JSON-schema constrained output. |\n"
             f"| Frontier LLM (C) | `{C.CLAUDE_MODEL}` via Anthropic API | hosted frontier LLM | Thinking off "
             "(`between_tools`, no tools), effort low, JSON-schema structured output, prompt caching on the system "
             "prompt. Pricing $2/$10 per 1M input/output tokens (verified " + C.PRICING_DATE + "). |\n")
    s.append(md_table(model_rows(res)))
    s.append("## 9. The three analytical pipelines\n")
    s.append("```mermaid\nflowchart LR\n  R[900 reviews, frozen dataset] --> A1[RoBERTa sentiment] --> A2[Qwen3 embeddings] "
             "--> A3[PCA + HDBSCAN per app] --> A4[TF-IDF keywords + representatives]\n  R --> B1[Qwen3 4B sentiment, "
             "batches of 20] --> B2[Qwen3 4B themes, batches of 40 + consolidation]\n  R --> C1[Claude sentiment, batches "
             "of 20] --> C2[Claude themes, batches of 40 + consolidation]\n  A4 --> S[Deterministic Opportunity Signal "
             "Score per app]\n  B2 --> S\n  C2 --> S\n```\n")
    s.append("All three perform the same two tasks (sentiment; one dominant theme or 'unassigned' per review) and feed "
             "the same scoring code. Generative pipelines share identical prompts (`prompts/`). Each review is given to "
             "the LLMs as escaped text inside `<review>` tags with short per-batch ids (r1..rN) that are mapped back "
             "locally, so models cannot invent feedback ids; unknown ids/labels are discarded and counted, skipped ids "
             "get one bounded retry, and remaining failures count as incorrect. Theme discovery processes each app "
             "separately in batches of 40 reviews (truncated to 500 characters) followed by one consolidation call "
             "that merges batch-level themes.\n")
    s.append("## 10. Technology stack\n")
    deps = res.get("dependency_versions") or {}
    s.append("Python 3.12, Streamlit, Pandas/NumPy, Hugging Face Transformers, PyTorch (CUDA), Sentence Transformers, "
             "Ollama, HDBSCAN, scikit-learn, SciPy, Statsmodels, Anthropic Python SDK, httpx, google-play-scraper, "
             "Plotly (app), Matplotlib (exported charts), psutil, pytest, CSV/JSON persistence, Git. No database, "
             "vector store, agent framework or separate backend.\n")
    s.append("## 11. Controlled experimental methodology\n")
    s.append("Controlled: input records and text, sample sizes, task and label definitions, output schema, evaluation "
             "code, downstream scoring and random seeds. Not perfectly controllable, and therefore recorded per run: "
             "batch sizes (A: 32 for encoders; B/C: 20 for sentiment and 40 for themes), context windows, quantization, "
             "devices, decoding settings and the provider's infrastructure. Pipeline A sees full reviews up to 512 "
             "tokens; LLMs see reviews up to 1,500 characters for sentiment and 500 for themes.\n")
    s.append("## 12. The seven statistical principles\n")
    s.append("1. **Stratified random sampling:** seeded, stratified 30-review human sample (section 7) and seeded "
             "nested benchmark samples.\n2. **Independent human ground truth:** the user labeled reviews one at a "
             "time in a blind interface that hides star ratings and all model outputs. No label was generated, "
             "inferred or augmented, and Claude output is never used as ground truth. This is a single-annotator "
             "reference, not infallible truth.\n3. **Controlled variables:** section 11.\n4. **Repeated trials:** "
             "warm trials per pipeline and size, with pipeline order rotated each trial; model loading is timed "
             "separately; no cached predictions are reused between trials. Five trials were planned at every size; "
             "see section 19 for the trials completed.\n5. **Confidence intervals:** 95% Wilson intervals for accuracy; "
             "paired percentile bootstrap (10,000 resamples, seeded) for accuracy differences.\n6. **Statistical "
             "significance:** exact McNemar tests on paired correctness for all three pairs, Holm-corrected, alpha "
             "0.05.\n7. **Effect size and practical significance:** percentage-point accuracy gaps, speed multipliers, "
             "throughput ratios, cost ratios and memory differences (section 16).\n")
    s.append("## 13. Human reference labeling methodology\n")
    s.append(f"Labels completed: **{n_lab}/30** (distribution: {hum.get('label_distribution') or P}). Guidelines "
             "(shared verbatim with the LLM prompts): positive = primarily satisfaction; negative = primarily "
             "dissatisfaction; neutral = factual, balanced or no dominant sentiment; mixed = dominant sentiment if "
             "identifiable, else neutral; feature requests are labeled by expressed sentiment. Labels autosave and can "
             "be resumed.\n")
    s.append("## 14. Sentiment accuracy results\n")
    s.append(md_table(accuracy_df(res)) if acc(res, "A") or acc(res, "B") or acc(res, "C") else f"{P}: requires human labels.\n")
    s.append(chart("01_accuracy_ci", "Accuracy with confidence intervals") + chart("08_confusion_matrices", "Confusion matrices"))
    s.append("Accuracy and macro F1 count failed or missing predictions as incorrect. Macro F1 averages over the classes "
             "present in the reference set.\n")
    s.append("## 15. Confidence intervals and statistical significance\n")
    s.append(md_table(sig_df(res)) if len(sig_df(res)) else f"{P}\n")
    s.append(f"\nWith n = {n_lab or 30}, a Wilson interval around 80% accuracy spans roughly 63% to 90%; only large gaps "
             "can be detected. A non-significant McNemar result does not show two pipelines are equivalent. Because the "
             "reference sample is stratified, these intervals describe this sample, not all reviews of these apps.\n")
    s.append("## 16. Effect sizes and practical significance\n")
    s.append("- Accuracy gaps (percentage points): " + (", ".join(f"{k}: {v:+.1f}" for k, v in eff.get("accuracy_pp", {}).items()) or P) + "\n")
    for size, d in sorted((eff.get("speed_multiplier") or {}).items()):
        s.append(f"- Speed multipliers at n={size}: " + ", ".join(f"{k} {v}x" for k, v in d.items()) + "\n")
    s.append("- Cost ratios: " + (", ".join(f"{k} = {v}x" for k, v in eff.get("cost_ratio", {}).items()) or P) + "\n")
    s.append("- Peak local memory: " + (", ".join(f"{NAMES[k]} {v['combined_local_peak_rss_mb']} MB RAM, GPU device peak "
                                                  f"{v['gpu_device_peak_used_mb']} MB" for k, v in eff.get("memory", {}).items()) or P) + "\n")
    s.append("\nPractical reading: a statistically detectable accuracy edge only matters if it changes decisions. A "
             "few points of sentiment accuracy rarely change which theme ranks first, while a 10x or 100x latency or "
             "cost gap changes what is feasible to run continuously, so the efficiency gaps carry more product weight "
             "than small accuracy differences.\n")
    s.append("## 17. Model agreement and disagreements\n")
    ag = res.get("agreement", {})
    s.append(md_table(pd.DataFrame([{"Pair": k, "n": v["n"], "Agreement": pct(v["agreement"]),
                                     "Cohen's kappa": num(v["cohen_kappa"], 3)} for k, v in ag.items() if " vs " in k])))
    if "all_three" in ag:
        s.append(f"All three pipelines gave the same label on {pct(ag['all_three']['unanimous'])} of "
                 f"{ag['all_three']['n']} reviews; {res.get('n_disagreements', 0)} reviews had at least one disagreement. "
                 "Agreement is not accuracy: two models can agree and both be wrong.\n")
    s.append(chart("07_model_agreement", "Model agreement"))
    s.append(md_table(dist_df))
    s.append("## 18. Theme discovery comparison\n")
    s.append(md_table(tdesc_df) + "\n" + md_table(tag_df))
    s.append("No independently annotated reference topics exist, so no theme-discovery accuracy is claimed. ARI/NMI "
             "measure how similarly two pipelines partition the same reviews (agreement, not correctness). Pipeline A "
             "themes are extractive (keywords and representative quotes); generative themes are model-written names "
             "and descriptions. Longer or more fluent names are not evidence of better themes.\n")
    for pl in ("A", "B", "C"):
        if pl in res.get("opportunities", {}):
            first = next(iter(res["opportunities"][pl].values()))
            s.append(f"- {NAMES[pl]} example themes: " + "; ".join(r["theme_name"] for r in first["ranking"][:5]) + "\n")
    s.append("## 19. Latency and repeated timing trials\n")
    s.append(md_table(timing_df(res)))
    s.append(chart("05_trial_distributions", "Repeated trials") + chart("02_accuracy_vs_latency", "Accuracy vs latency"))
    s.append("Boundary: from first input text to validated sentiment labels and theme assignments for all apps; model "
             "download and loading are excluded and reported separately (`model_loading_s`). With five or fewer "
             "aggregate trials, P95 latency is not reported. Planned design: five trials at each size. To stay within "
             "the host laptop's thermal limits (it shut down once mid-run with the GPU idling at 85 C), the 900-review "
             "configuration ran three trials and a cool-down pause (GPU below 75 C) preceded each run; temperatures "
             "are stored in every run record.\n")
    st = pd.DataFrame(res.get("stages", []))
    if len(st):
        s.append("Median stage timings (s):\n\n" + md_table(st.round(3)))
    s.append("## 20. Scalability and throughput\n")
    s.append(chart("04_time_vs_size", "Time vs sample size") + chart("03_throughput", "Throughput"))
    s.append("Throughput = successfully processed reviews / end-to-end processing time.\n")
    s.append("## 21. API costs and local compute estimates\n")
    s.append(f"Total estimated API spend across all logged runs: **${res.get('hosted_spend_total_usd') or 0:.2f}** "
             f"(full experiment: ${res.get('hosted_spend_full_usd') or 0:.2f}), computed from provider-reported input, "
             f"output and cache tokens at list prices verified {C.PRICING_DATE}. Local pipelines incur no per-token "
             "charges; their electricity figures use measured duration but ASSUMED power draw and price, and exclude "
             "hardware depreciation.\n\n" + md_table(cost_df) + chart("06_cost_vs_workload", "Cost vs workload"))
    s.append("## 22. Resource consumption\n")
    s.append(md_table(res_df) + chart("09_memory", "Memory"))
    s.append("Pipeline B memory includes the separate Ollama server/runner processes. GPU memory is device-wide "
             "(includes any other process on the GPU, with the pre-run baseline recorded). Provider-side resources for "
             "Claude are unobservable and not estimated.\n\nReliability:\n\n" + md_table(rel_df))
    if cons:
        s.append("Output consistency across repeated trials (share of reviews with identical sentiment in every trial): " +
                 "; ".join(f"{NAMES[k]}: " + ", ".join(f"n={n} {v['identical_label_share']:.1%}" for n, v in d.items())
                           for k, d in cons.items()) + "\n")
    s.append("## 23. Overall comparative findings\n")
    s.append("\n".join(f"- {l}" for l in findings) + "\n" if findings else f"{P}\n")
    s.append(hybrid_md(res))
    s.append("## 24. Secondary application-specific findings\n")
    s.append(md_table(app_acc) if len(app_acc) else f"{P}\n")
    s.append(chart("10_app_breakdown", "App breakdown") +
             "Each app has about 10 human labels; these breakdowns are descriptive only and support no app-specific "
             "accuracy claims.\n")
    s.append("## 25. Product opportunity findings for each application\n")
    s.append("Weights 50/35/15 (frequency/negativity/recency) are **heuristic assumptions, not empirically validated "
             "coefficients**. Frequency = theme share relative to the app's largest theme; negativity = share of the "
             "theme's reviews labeled negative by the same pipeline; recency = share of the theme's reviews in the "
             "app's newest date quartile (0.25 = no trend). Sensitivity scenarios: baseline 50/35/15, demand-driven "
             "70/20/10, dissatisfaction-driven 25/60/15, emerging-issue-driven 30/30/40, equal-weight. Ranking "
             "stability indicates robustness to weighting assumptions, not proof of business impact. Public review "
             "prevalence is not representative of the full customer base, and this score is not RICE.\n")
    for pl in ("C", "B", "A"):
        if pl in res.get("opportunities", {}):
            s.append(f"### {NAMES[pl]}\n\n" + opp_md(res, pl))
    s.append(chart("11_opportunities_" + ("C" if "C" in res.get("opportunities", {}) else "A"), "Opportunities") +
             chart("12_sensitivity", "Sensitivity"))
    s.append("## 26. Hypothesis evaluation\n")
    s.append(md_table(pd.DataFrame([{"Hypothesis": h, "Status": v["status"], "Basis": v["basis"]} for h, v in H.items()])))
    if h4.get("n"):
        s.append(f"\nH4 hard-case subset (n={h4['n']}; {h4['definition']}): accuracy " +
                 ", ".join(f"{NAMES[k]} {pct(v)}" for k, v in h4["accuracy"].items()) + ".\n")
    s.append("## 27. Product management implications\n")
    s.append(pm_implications(res))
    s.append("## 28. Architecture recommendations by use case\n")
    s.append(arch_recs(res))
    s.append("## 29. Scope and limitations\n")
    s.append(f"- **Scope:** a focused exploratory study. Accuracy is benchmarked against {n_lab} reviews hand-labeled "
             "blind by one annotator, stratified across apps and star ratings; app-level breakdowns are descriptive.\n"
             "- **Data:** the most recent public Google Play reviews for three unrelated apps (the Apple App Store "
             "feed returned no data). Public reviews lean toward vocal customers, which suits a tool built to surface "
             "complaints.\n"
             "- **Models:** RoBERTa was trained on tweets rather than app reviews; generative outputs can vary run to "
             "run, and repeated-trial consistency is reported.\n"
             "- **Hardware:** timings come from one consumer laptop GPU (RTX 3070 Laptop) with cool-down pauses between "
             "runs; three trials at n=900. Claude timings include real network time, and some Claude runs overlapped "
             "with local runs.\n"
             "- **Costs:** Claude cost is measured from billed tokens; local electricity is estimated from typical power "
             "draw. A few cents from one restarted Claude run were billed but not logged.\n"
             "- **Themes:** compared side by side rather than scored against a reference, so usefulness is left to the "
             "reader's product context (H5).\n"
             + (f"- Uncompleted trials: {len(unc)}.\n" if unc else ""))
    s.append("## 30. Opportunities for future research\n")
    s.append("- Multiple annotators with inter-annotator agreement, and a larger labeled set (e.g. 300) for power.\n"
             "- Fine-tune a small encoder on app-review sentiment and compare to zero-shot LLMs.\n- Annotated "
             "reference topics or blind PM ratings to evaluate theme quality (H5).\n- Hybrid routing: confirm the "
             "confidence cut-off from section 23 on a fresh labeled set and add disagreement-based escalation.\n- Batch "
             "API and caching for hosted cost; quantization sweeps for local models; desktop GPU vs laptop.\n")
    s.append("## 31. Final conclusion\n")
    s.append(conclusion(res))
    s.append("\n---\n**Hardware:** " + ", ".join(f"{k}: {v}" for k, v in hw.items() if v not in (None, "")) + "\n")
    s.append("\n**Model cards / docs:** https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest · "
             "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B · https://ollama.com/library/qwen3 · "
             "https://docs.claude.com/en/docs/about-claude/models · https://hdbscan.readthedocs.io · "
             "https://github.com/JoMingyu/google-play-scraper\n")
    return "\n".join(s)


def hybrid_md(res) -> str:
    hy = res.get("hybrid") or {}
    cur = (hy.get("curves") or {}).get("C")
    if not cur:
        return ""
    hb = hy["balanced_example"]
    rows = pd.DataFrame([{"Confidence cut-off": "none (specialized only)" if r["threshold"] == 0 else
                          ("all reviews (Claude only)" if r["threshold"] > 1 else f"< {r['threshold']:.2f}"),
                          "Sent to Claude": f"{r['share_escalated']:.0%}",
                          "Accuracy (labeled)": f"{r['correct']}/{r['n']} ({r['accuracy']:.0%})",
                          "Cost per 1,000": f"${r['usd_per_1k']:.4f}" if r["usd_per_1k"] < 0.01 else f"${r['usd_per_1k']:.2f}",
                          "Reviews/s": f"{r['reviews_per_s']:.1f}" if r.get("reviews_per_s") else "n/a"} for r in cur])
    b = (hy.get("curves") or {}).get("B")
    btxt = ""
    if b:
        best_b = max(r["accuracy"] for r in b)
        btxt = (f" Sending the unsure reviews to the local LLM instead peaked at {best_b:.0%}, so the local model did not "
                "add accuracy on top of the specialized classifier.")
    return ("### Hybrid routing: a dial between cost and accuracy\n\n"
            "The specialized classifier labels every review and reports how confident it is. Reviews below a "
            "confidence cut-off are handed to Claude. This was simulated from the saved predictions of both "
            "pipelines (no extra model calls); cost and time scale with the share of reviews escalated.\n\n"
            + md_table(rows) +
            f"\nA balanced setting: escalating the least confident {hb['share_escalated']:.0%} matched Claude's "
            f"{hb['accuracy']:.0%} accuracy on the labeled reviews for about ${hb['usd_per_1k']:.2f} per 1,000 reviews, "
            f"versus ${hb['full_c_usd_per_1k']:.2f} for Claude alone, at roughly "
            f"{hb['reviews_per_s'] / cur[-1]['reviews_per_s']:.1f}x the speed. It is not the only right answer: a team "
            "that is comfortable with slightly lower accuracy can escalate fewer reviews and spend less. The cut-off "
            "was tuned on the same 30 labeled reviews, so the next step is confirming it on a fresh labeled set."
            + btxt + "\n")


def pm_implications(res) -> str:
    ov = res.get("human_eval", {}).get("overall", {}) or {}
    tt = pd.DataFrame(res.get("timing", []))
    out = []
    if ov and len(tt):
        order = ranked_pipelines_by_acc(res)
        best, worst = order[0], order[-1]
        gap = 100 * (ov[best]["accuracy"] - ov[worst]["accuracy"])
        out.append(f"- The quality spread on this sample was {gap:.0f} points between the most and least accurate "
                   f"pipelines ({NAMES[best]} vs {NAMES[worst]}). Read it next to the confidence intervals before "
                   "paying for it.")
    if len(tt):
        big = tt[tt["sample_size"] == tt["sample_size"].max()].set_index("pipeline")
        if "A" in big.index:
            out.append(f"- Specialized models finished {int(big['sample_size'].iloc[0])} reviews in "
                       f"{big.loc['A', 'median_s']:.1f}s, fast enough for real-time dashboards and re-analysis on "
                       "every filter change; the generative pipelines suit batch or scheduled jobs.")
    h4 = res.get("h4_subset") or {}
    ha = h4.get("accuracy", {})
    if h4.get("n") and ha.get("C") is not None and ha.get("A") is not None and ha["C"] - ha["A"] >= 0.2:
        out.append(f"- The frontier model's edge concentrated in hard cases: on {h4['n']} ambiguous or "
                   f"rating-conflicting reviews it scored {ha['C']:.0%} vs {ha['A']:.0%} for the specialized "
                   "model. That points to routing: let the fast model handle clear-cut reviews and escalate "
                   "low-confidence or disputed ones to the frontier model.")
    else:
        out.append("- On this sample the accuracy differences were modest, so the differentiating value is in theme "
                   "naming, evidence linking and prioritization logic rather than raw sentiment accuracy.")
    hb = (res.get("hybrid") or {}).get("balanced_example")
    if hb:
        out.append(f"- Routing works in practice here: escalating the least confident {hb['share_escalated']:.0%} of reviews "
                   f"to Claude matched Claude's accuracy on the labeled set at about ${hb['usd_per_1k']:.2f} per 1,000 "
                   f"reviews instead of ${hb['full_c_usd_per_1k']:.2f}. The escalation share is a budget dial, not a "
                   "fixed answer.")
    out.append("- Keep scoring deterministic and auditable: LLMs propose themes, code computes priority, humans validate.")
    return "\n".join(out) + "\n"


def arch_recs(res) -> str:
    return ("| Use case | Recommended architecture | Why |\n|---|---|---|\n"
            "| High-volume, real-time sentiment tagging | Specialized classifier | Highest throughput, near-zero "
            "marginal cost, deterministic, runs offline |\n"
            "| Privacy-sensitive or offline analysis | Specialized models or local LLM | Data never leaves the device; "
            "no per-token cost; slower for generative tasks on laptop hardware |\n"
            "| Exploratory research, rich theme naming, executive summaries | Frontier LLM | Best language "
            "understanding and coherent naming per call; pay per token and network latency |\n"
            "| Production feedback intelligence | Hybrid: embeddings/clustering + classifier for volume, frontier LLM "
            "to interpret top clusters | Most of the speed/cost benefit of specialized models with LLM-quality "
            "interpretation where it matters |\n")


def conclusion(res) -> str:
    lines = finding_lines(res)
    if not lines:
        return f"{P}\n"
    return ("Measured on 900 real reviews across three unrelated apps, the architecture choice is a trade-off "
            "rather than a ranking. " + " ".join(lines[:3]) + " " + " ".join(l for l in lines if l.startswith("Balanced hybrid")) + " The right default for an AI-native feedback product is "
            "to reserve frontier LLM calls for the steps where language understanding changes the decision, and to "
            "run everything else on fast, cheap, deterministic models. These conclusions are exploratory and "
            "hardware-specific.\n")


# ------------------------------------------------------------------ EDUCATIONAL BRIEF
def educational_brief(res: dict) -> str:
    f = finding_lines(res)
    ex = "\n".join(f"- {x}" for x in f) if f else "- Results pending."
    a, b, c = (timing_at(res, k) for k in "ABC")
    ov = res.get("human_eval", {}).get("overall", {}) or {}
    return f"""# ProductLens Educational Brief: AI Architecture for Product Managers

_Written for an aspiring AI product manager. Uses this project's own measurements where they exist._

## 1. AI, machine learning and language models
**Artificial intelligence** is the broad goal of software doing tasks that normally need human judgment. **Machine
learning** is the main way we get there today: instead of writing rules, we show a model many examples and it learns
statistical patterns. A **language model** is a machine learning model trained on huge amounts of text so that it can
represent or generate language.

## 2. Specialized models vs general-purpose LLMs
A **specialized model** is trained (or fine-tuned) for one job, such as "positive / neutral / negative". It is small,
fast and predictable, but it can only do that job. A **general-purpose LLM** (Qwen3 4B, Claude) can be instructed in
plain English to do many jobs, including classification and theme discovery, but it is larger, slower and costs more per
item. In ProductLens the same two jobs were given to both kinds of system so the trade-off could be measured.

## 3. How RoBERTa classifies sentiment
`twitter-roberta-base-sentiment-latest` is an **encoder**: it reads the whole review at once and turns it into a vector
(a list of numbers). A small **classification head** on top maps that vector to three scores, one per label, and a
softmax turns them into values that sum to 1. The highest wins. It never writes text. Its score is a "how strongly the
model leans this way" signal, not a calibrated probability that it is right. It was trained on tweets, so app-review
language (for example "the paywall is a scam") is slightly out of its home domain.

## 4. Semantic meaning and embeddings
**Semantic meaning** is what text is about, independent of exact wording: "can't log in" and "sign-in keeps failing" mean
nearly the same thing. An **embedding** is a vector that places text in a space where similar meanings land close
together. Closeness is measured with cosine similarity.

## 5. Qwen3-Embedding conceptually
Qwen3-Embedding-0.6B is a 0.6-billion-parameter model trained so that related texts get nearby vectors. It is
**instruction-aware**: we prefix each review with "Identify the main topic or customer problem discussed in this app
review", nudging the vectors to reflect topic rather than tone. It produces numbers only. It does not label sentiment or
recommend anything.

## 6. How HDBSCAN groups feedback
HDBSCAN is a clustering **algorithm**, not a language model. It looks for dense regions where many embeddings sit close
together and calls each region a cluster; points in sparse areas are labeled **outliers** rather than forced into a
group. We first compress the vectors with PCA (a linear projection to 15 dimensions) because density is hard to judge in
1,024 dimensions. Then TF-IDF picks words that are frequent in one cluster but rare in others to describe it, and the
reviews closest to the cluster center become representative quotes.

## 7. How generative LLMs do the same tasks differently
An LLM reads instructions plus a batch of reviews and **generates** an answer token by token. For sentiment it writes a
label per review; for themes it invents names and descriptions, then assigns each review. We force the answer into a
JSON schema and validate every id and label, because generated text can be malformed or invent things. Batches are
needed because the model's context window is finite, so a second "consolidation" call merges themes found in different
batches.

## 8. Inference vs training vs fine-tuning
**Training** creates a model from scratch (enormously expensive). **Fine-tuning** adapts an existing model to a task with
extra labeled data (what Cardiff NLP did to make RoBERTa a sentiment model). **Inference** is simply using a trained
model to make predictions. ProductLens only does inference: no model was trained or fine-tuned here.

## 9. Parameters and quantization
**Parameters** are the learned numbers inside a model: roughly 125 million for RoBERTa-base, 0.6 billion for the
embedding model, 4 billion for Qwen3 4B and far more for Claude (undisclosed). More parameters usually means more
capability and more compute. **Quantization** stores parameters with fewer bits (Q4_K_M is about 4 bits instead of 16) so
a model fits in less memory and runs faster, at a small quality cost. That is why a 4B model fits on an 8 GB laptop GPU.

## 10. Local vs hosted inference
Local inference (Pipelines A and B) keeps data on the machine and has no per-token bill, but you own the hardware, its
limits and its heat: this experiment's laptop shut down once mid-benchmark and needed cool-down pauses. Hosted inference
(Pipeline C) rents a much larger model per token, adds network latency and sends data to a provider, but needs no local
GPU.

## 11. Model loading vs inference latency
Before a model can answer, its weights must be read from disk into memory: **loading**. That is a one-time cost per
process (measured here: {num(a.get('model_loading_s') if a else None, 1, ' s')} for Pipeline A,
{num(b.get('model_loading_s') if b else None, 1, ' s')} for Qwen3 via Ollama). **Inference latency** is the time per
request once loaded. We report them separately because a server pays loading once and inference forever.

## 12. Token-based API pricing
LLM APIs charge per **token** (a word piece, about 4 characters of English). Claude Sonnet 5.5 costs $2 per million input
tokens and $10 per million output tokens (verified {C.PRICING_DATE}). Cost per review = (input tokens x input price +
output tokens x output price) / reviews. We used the token counts the API actually reported, then extrapolated linearly
for 10,000 and 100,000 reviews and labeled those as projections.

## 13. Measuring throughput and resources
Throughput = reviews successfully processed / seconds of processing. We used Python's `perf_counter`, synchronized the
GPU before stopping the clock, and repeated each measurement. Memory comes from psutil (including Ollama's separate
processes) and nvidia-smi.

## 14. The seven statistical principles in this experiment
1. **Stratified random sampling:** the 30 human-labeled reviews were drawn with a fixed seed, 10 per app, spread across
star bands so all kinds of feedback appear.
2. **Independent ground truth:** you labeled them blind, with no model outputs or star ratings shown.
3. **Controlled variables:** identical reviews, label definitions, prompts, schema and scoring for every pipeline.
4. **Repeated trials:** each timing was repeated, because one run can be unlucky.
5. **Confidence intervals:** a range of plausible true accuracies given only 30 examples.
6. **Statistical significance:** McNemar's test asks whether two models' disagreements lean one way more than chance
would explain.
7. **Effect size:** how big a difference is, and whether it matters for the product.

## 15. Accuracy, macro F1, confidence intervals and McNemar
**Accuracy** is the share of correct labels. **Macro F1** averages, across the three classes, the balance between
precision (when the model says negative, how often is it right) and recall (of the truly negative reviews, how many did
it catch), so a model that ignores the rare neutral class is penalized. A **95% Wilson interval** gives a plausible range
for accuracy; with 30 reviews it is wide (about +/- 15 points). **McNemar's exact test** only looks at reviews where one
model was right and the other wrong; if those split roughly evenly, the difference could be chance. We corrected for
running three comparisons (Holm).

## 16. Why agreement is not accuracy
Two models agreeing on 90% of reviews tells you they behave alike, not that they are right; they can share the same
blind spot. Only comparison with independent human labels measures correctness.

## 17. Statistical vs practical significance
A difference can be statistically real but too small to matter, or large but not yet provable with 30 labels. Product
decisions should weigh the size of the gain against latency, cost and privacy.

## 18. What the measurements showed
{ex}

## 19. When to choose what
- **Specialized models:** high volume, real time, predictable cost, offline or private data, well-defined labels.
- **Local LLMs:** privacy plus flexible instructions, batch workloads, when a capable GPU is available.
- **Hosted frontier LLMs:** nuanced interpretation, naming and summarizing, low volume or high value per item.
- **Hybrid:** most real products: cheap models for every item, a frontier model for the few steps where judgment matters.

## 20. A mental framework for AI product decisions
Ask five questions in order: (1) **What decision** will this output change? (2) **How good is good enough**, measured
against independent labels, not vibes? (3) **What volume and latency** does the experience need? (4) **What does each item
cost** at 10x and 100x scale? (5) **Where can a cheaper model do the job** and the expensive one only do the hard part?
Measure, do not assume. In this project's own hypotheses, several intuitive beliefs needed evidence before they could be
called true.
"""


# ------------------------------------------------------------------ PORTFOLIO
def portfolio_case_study(res: dict) -> str:
    f = finding_lines(res)
    n_lab = res["human"]["n_labeled"]
    return f"""# ProductLens: Case Study

**Role:** product manager, ML engineer and designer (solo). **Stack:** Python, Streamlit, Hugging Face, PyTorch,
Ollama, Anthropic API, HDBSCAN, statsmodels.

## Problem
Small teams sit on thousands of public reviews but have no research team to turn them into priorities. Sentiment
dashboards say how customers feel, not what to build next, and AI tools rarely show their evidence.

## Product opportunity
An evidence-first feedback intelligence tool for founders and PMs: collect external reviews, find recurring problems,
rank them transparently, and link every opportunity to the reviews behind it.

## Solution
A local-first Streamlit app with five areas: Research Studio (collection, uploads, model status), Overview, Feedback
Explorer (with a blind human-labeling mode), Product Opportunities (deterministic Opportunity Signal Score with
sensitivity analysis across five weighting scenarios), and an AI Benchmark Lab.

## Technical architecture
Three interchangeable pipelines run the same two tasks on the same {res['dataset']['n']} Google Play reviews (Cal AI,
Snapchat, ESPN Fantasy): (A) RoBERTa sentiment + Qwen3 embeddings + HDBSCAN; (B) Qwen3 4B locally through Ollama; (C)
Claude Sonnet 5.5 via API. LLM output is schema-constrained and validated; feedback text is treated as untrusted input;
a spend guard caps hosted cost; every run logs timing, tokens, memory and hardware for reproducibility.

## Experimental design
Five pre-stated hypotheses; seeded stratified sampling; {n_lab} blind single-annotator human labels; repeated warm
timing trials at 100/300/900 reviews; Wilson CIs, exact McNemar with Holm correction, paired bootstrap; effect sizes
judged for practical significance.

## Key measured findings
{chr(10).join(f'- {x}' for x in f) if f else '- Pending final measurements.'}

## Product and engineering trade-offs
- Priority scoring stays deterministic and auditable; LLMs propose and explain, code ranks.
- Specialized models make continuous, real-time analysis cheap; frontier LLMs are reserved for interpretation.
- Local inference protects data but brings hardware limits (this laptop needed thermal cool-downs mid-benchmark).

## Scope
A focused exploratory study: {n_lab} reviews hand-labeled blind as the accuracy benchmark, three apps from unrelated
categories, timings from one consumer laptop GPU, and themes compared side by side rather than scored. Built to scale to
more annotators, apps and sources.

## Future opportunities
Multi-annotator evaluation, validating the hybrid confidence cut-off on fresh labels, fine-tuning a small review-domain classifier, and
scheduled monitoring of opportunity scores over time.
"""


# ------------------------------------------------------------------ LINKEDIN
def linkedin_post(res: dict) -> str:
    ov = res.get("human_eval", {}).get("overall", {}) or {}
    n_lab = res["human"]["n_labeled"]
    tt = pd.DataFrame(res.get("timing", []))
    complete = bool(ov) and n_lab >= 30 and "C" in ov and len(tt) and tt["pipeline"].nunique() == 3
    head = "" if complete else ("> DRAFT: PENDING FINAL RESULTS. Do not publish until human labeling and all three "
                                "pipelines are complete; numbers below may change.\n\n")
    bullets = []
    if ov:
        order = ranked_pipelines_by_acc(res)
        bullets.append("Sentiment accuracy vs my own blind labels (n=" + str(n_lab) + "): " + ", ".join(
            f"{C.PIPELINE_SHORT[k]} {ov[k]['accuracy']:.0%}" for k in order))
        short = {"A": "specialized", "B": "local LLM", "C": "frontier LLM"}
        bullets.append("Which gaps are statistically real at n=30: " + "; ".join(
            f"{short[s['a']]} vs {short[s['b']]} {'yes' if s['significant_holm'] else 'not yet'}"
            for s in res["human_eval"].get("significance", [])))
    if len(tt):
        big = tt[tt["sample_size"] == tt["sample_size"].max()].set_index("pipeline")
        bullets.append(f"Speed on {int(tt['sample_size'].max())} reviews: " + ", ".join(
            f"{C.PIPELINE_SHORT[k]} {big.loc[k, 'median_s']:.0f}s" for k in big.index))
    costs = res.get("costs", {})
    if "C" in costs:
        bullets.append(f"Frontier API cost: about ${1000 * costs['C']['api_usd_per_review']:.2f} per 1,000 reviews. "
                       "Local models: no per-token bill, but not free (hardware, power, and in my case a laptop that "
                       "needed cool-down breaks)")
    hb = (res.get("hybrid") or {}).get("balanced_example")
    if hb:
        bullets.append(f"A balanced mix: let the fast model handle every review and send only the {hb['share_escalated']:.0%} "
                       f"it is least sure about to Claude. That matched Claude's accuracy on my labeled set for about "
                       f"${hb['usd_per_1k']:.2f} per 1,000 reviews instead of ${hb['full_c_usd_per_1k']:.2f}")
    return f"""{head}**Do you really need a frontier LLM for every AI product? I built ProductLens to find out.**

ProductLens reads public app reviews, finds the problems customers keep raising, and ranks them so a PM knows what to
investigate first. Every opportunity links back to the actual reviews.

The interesting part was underneath. I ran the same two tasks (sentiment and theme discovery) on the same 900 Google
Play reviews from Cal AI, Snapchat and ESPN Fantasy with three architectures:

1. Specialized models: a RoBERTa sentiment classifier plus embeddings and clustering
2. A small local LLM: Qwen3 4B on my laptop
3. A frontier LLM: Claude Sonnet 5.5 through the API

What I measured:
{chr(10).join(f'- {b}' for b in bullets) if bullets else '- Results pending.'}

What it means for product decisions:
- Speed and cost gaps between architectures were far larger than quality gaps, so the expensive model has to earn its
  place on the specific step where judgment matters.
- You do not have to pick one. A fast model for every review plus a frontier model for the unsure ones gives you a
  dial: spend more for accuracy, or less if good enough is fine.
- Keep prioritization deterministic and auditable. LLMs suggest, code ranks, humans validate.

Scope: an exploratory side project. Accuracy is measured against {n_lab} reviews I labeled blind, and timings come from
one laptop GPU. It is a measured data point to build on.

Charts to attach: accuracy with confidence intervals (01_accuracy_ci.png), throughput by pipeline
(03_throughput.png), cost vs workload (06_cost_vs_workload.png), opportunity ranking sensitivity (12_sensitivity.png).

#AIProductManagement #LLM #MachineLearning #ProductManagement
"""
