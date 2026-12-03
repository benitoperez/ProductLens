"""Publication-style static charts (white background) for reports, slides and LinkedIn.

Interactive dark-mode charts live in the Streamlit app (src/ui/charts.py). These exports are
deliberately plain: white background, labeled axes with units, consistent pipeline colors.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config as C  # noqa: E402

COLORS = {"A": "#0284C7", "B": "#7C3AED", "C": "#D97706", "human": "#059669"}
NAMES = {"A": "Specialized ML", "B": "Local LLM (Qwen3 4B)", "C": "Frontier LLM (Claude Sonnet 5.5)"}


def _style():
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                         "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 13,
                         "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "-", "axes.edgecolor": "#888"})


def _save(fig, name: str, note: str | None = None) -> str:
    if note:
        fig.text(0.01, 0.01, note, fontsize=8, color="#666", ha="left", va="bottom")
    path = C.CHART_DIR / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    fig.savefig(C.CHART_DIR / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    return str(path)


def make_all_charts(res: dict) -> list[str]:
    _style()
    made = []
    for fn in (accuracy_ci, accuracy_vs_latency, throughput_bars, time_vs_size, trial_distributions,
               cost_vs_workload, disagreement_chart, confusion_matrices, memory_chart, app_breakdown,
               opportunity_charts, sensitivity_chart):
        try:
            out = fn(res)
            if out:
                made.extend(out if isinstance(out, list) else [out])
        except Exception as exc:  # a missing input must not block other charts
            print(f"chart {fn.__name__} skipped: {exc}")
    return made


def accuracy_ci(res):
    ov = res.get("human_eval", {}).get("overall", {})
    if not ov:
        return None
    keys = sorted(ov)
    acc = [ov[k]["accuracy"] * 100 for k in keys]
    lo = [acc[i] - ov[k]["ci_low"] * 100 for i, k in enumerate(keys)]
    hi = [ov[k]["ci_high"] * 100 - acc[i] for i, k in enumerate(keys)]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar([NAMES[k] for k in keys], acc, color=[COLORS[k] for k in keys], width=0.55, alpha=0.9)
    ax.errorbar([NAMES[k] for k in keys], acc, yerr=[lo, hi], fmt="none", ecolor="#222", capsize=6, lw=1.4)
    for i, a in enumerate(acc):
        ax.text(i, a + 1.5, f"{a:.0f}%", ha="center", va="bottom", fontweight="bold")
    n = ov[keys[0]]["n"]
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy vs. human labels (%)")
    ax.set_title(f"Sentiment accuracy with 95% Wilson CIs (n = {n} human-labeled reviews)")
    ax.tick_params(axis="x", labelsize=9)
    return _save(fig, "01_accuracy_ci", "Single annotator; exploratory sample. Wide intervals reflect n.")


def accuracy_vs_latency(res):
    ov = res.get("human_eval", {}).get("overall", {})
    tt = pd.DataFrame(res.get("timing", []))
    if not ov or tt.empty:
        return None
    big = tt[tt["sample_size"] == tt["sample_size"].max()].set_index("pipeline")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k in ov:
        if k not in big.index:
            continue
        x = big.loc[k, "median_latency_per_review_ms"]
        y = ov[k]["accuracy"] * 100
        ax.errorbar(x, y, yerr=[[y - ov[k]["ci_low"] * 100], [ov[k]["ci_high"] * 100 - y]], fmt="o", ms=11,
                    color=COLORS[k], capsize=5, label=NAMES[k])
    ax.set_xscale("log")
    ax.set_xlabel(f"Median processing time per review (ms, log scale; n={int(big.index.size and tt['sample_size'].max())} run)")
    ax.set_ylabel("Accuracy vs. human labels (%)")
    ax.set_title("Quality vs. speed trade-off")
    ax.legend(frameon=False, fontsize=9)
    return _save(fig, "02_accuracy_vs_latency", "Latency = end-to-end sentiment + theme discovery time / reviews.")


def throughput_bars(res):
    tt = pd.DataFrame(res.get("timing", []))
    if tt.empty:
        return None
    big = tt[tt["sample_size"] == tt["sample_size"].max()]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ks = list(big["pipeline"])
    vals = big["median_throughput"].tolist()
    err = [np.array(vals) - big["min_throughput"].values, big["max_throughput"].values - np.array(vals)]
    ax.barh([NAMES[k] for k in ks], vals, color=[COLORS[k] for k in ks], xerr=err, capsize=4, alpha=0.9)
    for i, (v, mx) in enumerate(zip(vals, big["max_throughput"].tolist())):
        ax.text(max(v, mx) * 1.2, i, f"{v:.2f} reviews/s", va="center", fontsize=10, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlim(right=max(big["max_throughput"]) * 6)
    ax.set_xlabel("Throughput (reviews per second, log scale; bars = median, whiskers = min-max)")
    ax.set_title(f"Throughput by pipeline (n = {int(big['sample_size'].iloc[0])} reviews, {int(big['trials'].max())} trials)")
    return _save(fig, "03_throughput")


def time_vs_size(res):
    tt = pd.DataFrame(res.get("timing", []))
    if tt.empty or tt["sample_size"].nunique() < 2:
        return None
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k, g in tt.groupby("pipeline"):
        g = g.sort_values("sample_size")
        ax.plot(g["sample_size"], g["median_s"], "-o", color=COLORS[k], label=NAMES[k], lw=2)
        ax.fill_between(g["sample_size"], g["min_s"], g["max_s"], color=COLORS[k], alpha=0.15)
    ax.set_xlabel("Sample size (reviews)")
    ax.set_ylabel("End-to-end processing time (s, log scale)")
    ax.set_yscale("log")
    ax.set_title("Processing time vs. workload size (median, min-max band)")
    ax.legend(frameon=False, fontsize=9)
    return _save(fig, "04_time_vs_size")


def trial_distributions(res):
    from src.benchmarking import load_runs

    runs = load_runs()
    if runs.empty:
        return None
    r = runs[(runs["config"] == "full") & (~runs["budget_hit"].astype(bool))]
    if r.empty:
        return None
    sizes = sorted(r["sample_size"].unique())
    fig, axes = plt.subplots(1, len(sizes), figsize=(4 * len(sizes), 4), squeeze=False)
    for ax, size in zip(axes[0], sizes):
        g = r[r["sample_size"] == size]
        ks = sorted(g["pipeline"].unique())
        for i, k in enumerate(ks):
            v = g[g["pipeline"] == k]["total_processing_time"]
            ax.scatter(np.full(len(v), i) + np.random.default_rng(0).uniform(-0.08, 0.08, len(v)), v,
                       color=COLORS[k], s=40, alpha=0.85)
            ax.hlines(v.median(), i - 0.25, i + 0.25, color="#222", lw=2)
        ax.set_xticks(range(len(ks)), [C.PIPELINE_SHORT[k] for k in ks], fontsize=9)
        ax.set_yscale("log")
        ax.set_title(f"n = {size}")
        ax.set_ylabel("Processing time (s, log)")
    fig.suptitle("Repeated warm trials (dots = trials, line = median)", fontweight="bold")
    fig.tight_layout()
    return _save(fig, "05_trial_distributions", "Five trials are too few for tail-latency (P95) estimates.")


def cost_vs_workload(res):
    costs = res.get("costs", {})
    if not costs:
        return None
    ns = np.array([100, 1_000, 10_000, 100_000])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k, v in costs.items():
        per = v["api_usd_per_review"] + v["electricity_usd_per_review_assumed"]
        if per <= 0:
            continue
        style = "-o" if k == "C" else "--s"
        lab = NAMES[k] + (" (API, measured tokens)" if k == "C" else " (electricity, assumed power)")
        ax.plot(ns, per * ns, style, color=COLORS[k], label=lab, lw=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Reviews processed (projected)")
    ax.set_ylabel("Marginal cost (USD, log)")
    ax.set_title("Marginal processing cost vs. workload (linear extrapolation)")
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, "06_cost_vs_workload", "Projections, not measurements. Excludes hardware, setup and engineering cost.")


def disagreement_chart(res):
    ag = res.get("agreement", {})
    pairs = {k: v for k, v in ag.items() if " vs " in k}
    if not pairs:
        return None
    fig, ax = plt.subplots(figsize=(7, 3.8))
    labels = [k.replace("A", "Specialized").replace("B", "Local LLM").replace("C", "Frontier") for k in pairs]
    vals = [100 * v["agreement"] for v in pairs.values()]
    ax.barh(labels, vals, color="#64748B")
    for i, (v, p) in enumerate(zip(vals, pairs.values())):
        k = p.get("cohen_kappa")
        ax.text(v + 1, i, f"{v:.0f}%  (kappa {k:.2f})" if k is not None else f"{v:.0f}%", va="center", fontsize=9)
    ax.set_xlim(0, 110)
    ax.set_xlabel("Pairwise sentiment agreement on all analyzed reviews (%)")
    ax.set_title("Model agreement (agreement is not accuracy)")
    return _save(fig, "07_model_agreement")


def confusion_matrices(res):
    ov = res.get("human_eval", {}).get("overall", {})
    if not ov:
        return None
    ks = sorted(ov)
    fig, axes = plt.subplots(1, len(ks), figsize=(4.2 * len(ks), 4), squeeze=False)
    for ax, k in zip(axes[0], ks):
        cm = np.array(ov[k]["confusion_matrix"]["matrix"])
        labs = ov[k]["confusion_matrix"]["labels"]
        plabs = ov[k]["confusion_matrix"]["pred_labels"]
        if cm[:, -1].sum() == 0:
            cm, plabs = cm[:, :-1], plabs[:-1]
        ax.imshow(cm, cmap="Blues")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "#111", fontsize=12)
        ax.set_xticks(range(len(plabs)), plabs, fontsize=9)
        ax.set_yticks(range(len(labs)), labs, fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Human label")
        ax.set_title(C.PIPELINE_SHORT[k])
        ax.grid(False)
    fig.suptitle("Sentiment confusion matrices vs. human labels", fontweight="bold")
    fig.tight_layout()
    return _save(fig, "08_confusion_matrices")


def memory_chart(res):
    rs = pd.DataFrame(res.get("resources", []))
    if rs.empty:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ks = list(rs["pipeline"])
    py = rs["python_peak_rss_mb"].fillna(0).values / 1024
    ol = rs["ollama_peak_rss_mb"].fillna(0).values / 1024 if "ollama_peak_rss_mb" in rs else np.zeros(len(ks))
    x = np.arange(len(ks))
    ax.bar(x, py, color=[COLORS[k] for k in ks], label="Python process RAM")
    ax.bar(x, ol, bottom=py, color="#94A3B8", label="Ollama processes RAM")
    if "gpu_device_peak_used_mb" in rs:
        g = rs["gpu_device_peak_used_mb"].fillna(0).values / 1024
        ax.scatter(x, g, marker="D", color="#111", zorder=3, label="GPU device memory in use (peak)")
    ax.set_xticks(x, [NAMES[k] for k in ks], fontsize=9)
    ax.set_ylabel("Peak memory (GB)")
    ax.set_title("Local resource consumption (peak observed)")
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, "09_memory", "Claude runs on provider hardware; its server-side resources are not observable.")


def app_breakdown(res):
    ba = res.get("human_eval", {}).get("by_app", {})
    if not ba:
        return None
    apps = sorted(ba)
    ks = sorted({k for a in apps for k in ba[a]})
    x = np.arange(len(apps))
    w = 0.8 / len(ks)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, k in enumerate(ks):
        vals = [100 * ba[a][k]["accuracy"] if k in ba[a] else np.nan for a in apps]
        ax.bar(x + i * w - 0.4 + w / 2, vals, w, color=COLORS[k], label=NAMES[k])
    names = [C.APP_BY_ID[a].product_name if a in C.APP_BY_ID else a for a in apps]
    ax.set_xticks(x, [f"{n}\n(n={ba[a][ks[0]]['n']})" for n, a in zip(names, apps)])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Accuracy by application (secondary, very small n)")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    return _save(fig, "10_app_breakdown", "About 10 labels per app: do not draw app-specific conclusions.")


def opportunity_charts(res):
    opp = res.get("opportunities", {})
    made = []
    for pl in ("A", "B", "C"):
        if pl not in opp:
            continue
        apps = sorted(opp[pl])
        fig, axes = plt.subplots(1, len(apps), figsize=(5.6 * len(apps), 4.6), squeeze=False)
        for ax, app in zip(axes[0], apps):
            r = pd.DataFrame(opp[pl][app]["ranking"]).head(6).iloc[::-1]
            w = opp[pl][app]["weights_used"]
            parts = {"frequency": "#0EA5E9", "negativity": "#EF4444", "recency": "#A3A3A3"}
            left = np.zeros(len(r))
            for comp, col in parts.items():
                vals = 100 * w[comp] * r[comp].fillna(0).values
                ax.barh(range(len(r)), vals, left=left, color=col, label=comp)
                left += vals
            ax.set_yticks(range(len(r)), [str(t)[:34] for t in r["theme_name"]], fontsize=8)
            ax.set_xlim(0, 100)
            ax.set_xlabel("Opportunity Signal Score (0-100)")
            ax.set_title(C.APP_BY_ID[app].product_name if app in C.APP_BY_ID else app)
        axes[0][0].legend(frameon=False, fontsize=8, loc="lower right")
        fig.suptitle(f"Top opportunities by app - {NAMES[pl]} (baseline heuristic weights)", fontweight="bold")
        fig.tight_layout()
        made.append(_save(fig, f"11_opportunities_{pl}", "Discovery proxy from public reviews; not a business-impact estimate."))
    return made


def sensitivity_chart(res):
    opp = res.get("opportunities", {})
    pl = "C" if "C" in opp else ("B" if "B" in opp else ("A" if "A" in opp else None))
    if pl is None:
        return None
    apps = sorted(opp[pl])
    fig, axes = plt.subplots(1, len(apps), figsize=(5.6 * len(apps), 4.6), squeeze=False)
    scen = list(C.SENSITIVITY_SCENARIOS)
    for ax, app in zip(axes[0], apps):
        s = pd.DataFrame(opp[pl][app]["sensitivity"]).head(8)
        for _, row in s.iterrows():
            ax.plot(range(len(scen)), [row[c] for c in scen], "-o", lw=1.5, ms=4, label=str(row["theme_name"])[:28])
        ax.invert_yaxis()
        ax.set_xticks(range(len(scen)), [x.replace("-driven", "").replace("-", " ") for x in scen], rotation=30,
                      fontsize=8)
        ax.set_ylabel("Rank (1 = highest priority)")
        ax.set_title(C.APP_BY_ID[app].product_name if app in C.APP_BY_ID else app)
        ax.legend(frameon=False, fontsize=6, loc="lower left")
    fig.suptitle(f"Opportunity rank under alternative weightings ({NAMES[pl]})", fontweight="bold")
    fig.tight_layout()
    return _save(fig, "12_sensitivity", "Stability = robustness to weighting assumptions, not proof of business impact.")
