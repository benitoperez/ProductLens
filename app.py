"""ProductLens: AI product intelligence & model benchmarking (Streamlit).

Launch:  streamlit run app.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src import config as C
from src.ui import charts as ch
from src.ui import data as D
from src.ui.styles import badge, card, esc, inject, kpi_row, pipeline_chip, section, working

st.set_page_config(page_title="ProductLens", page_icon="◎", layout="wide", initial_sidebar_state="expanded")
inject()

ROOT = Path(__file__).resolve().parent
SS = st.session_state
SS.setdefault("api_key", "")
SS.setdefault("hosted_authorized", False)
SS.setdefault("label_idx", 0)
SS.setdefault("weights", dict(C.DEFAULT_WEIGHTS))
SS.setdefault("watts", C.DEFAULT_POWER_WATTS)
SS.setdefault("usd_kwh", C.DEFAULT_ELECTRICITY_USD_PER_KWH)
SS.setdefault("spend_limit", C.API_SPEND_LIMIT)
SS.setdefault("claude_model", C.CLAUDE_MODEL)


def api_key() -> str | None:
    return SS.api_key or os.getenv("ANTHROPIC_API_KEY") or None


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def table(df, **kw):
    st.dataframe(df, width="stretch", hide_index=True, **kw)


def pct(x, nd=0):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{nd}f}%"


# ------------------------------------------------------------------ sidebar (global context + filters)
with st.sidebar:
    st.markdown('<div class="pl-hero"><div class="pl-orb" style="animation:none;width:26px;height:26px"></div>'
                '<div class="title" style="font-size:1.2rem">ProductLens</div></div>', unsafe_allow_html=True)
    choice = st.selectbox("Dataset", D.list_datasets(), help="Real research data, your uploads, or a clearly "
                                                              "labeled synthetic demo.")
    kind = D.dataset_kind(choice)
    st.markdown(badge({"real": "REAL PUBLIC REVIEWS", "uploaded": "UPLOADED DATA",
                       "synthetic": "SYNTHETIC DEMO DATA"}[kind], {"real": "real", "uploaded": "up",
                                                                   "synthetic": "syn"}[kind]), unsafe_allow_html=True)
    df_all = D.load_frame(choice)
    results = D.load_results(choice) if len(df_all) else {}
    avail = sorted(results)
    st.markdown("---")
    st.caption("FILTERS")
    apps = sorted(df_all["product_name"].unique()) if len(df_all) else []
    f_apps = st.multiselect("Application", apps, default=apps)
    pipe_sel = st.radio("Pipeline view", avail or ["A"], format_func=lambda k: f"{k} · {C.PIPELINE_SHORT[k]}",
                        horizontal=False, disabled=not avail)
    f_sent = st.multiselect("Sentiment", list(C.SENTIMENT_LABELS), default=list(C.SENTIMENT_LABELS))
    sources = sorted(df_all["source"].unique()) if len(df_all) else []
    f_src = st.multiselect("Source", sources, default=sources)
    dates = pd.to_datetime(df_all["review_date"], errors="coerce", utc=True) if len(df_all) else pd.Series(dtype=float)
    f_dates = None
    if len(dates.dropna()):
        lo, hi = dates.min().date(), dates.max().date()
        f_dates = st.date_input("Review date", (lo, hi), min_value=lo, max_value=hi)
    st.markdown("---")
    st.caption("Exploratory research tool. Public reviews are a biased sample of customers; scores are discovery "
               "proxies, not business-impact estimates.")


def themed_frame(pipe: str) -> pd.DataFrame:
    """Dataset joined with one pipeline's sentiment + theme, after sidebar filters."""
    d = df_all.copy()
    if pipe in results:
        r = results[pipe]
        d = d.merge(r["predictions"][["feedback_id", "sentiment_label", "confidence"]], on="feedback_id", how="left") \
            .merge(r["assignments"], on="feedback_id", how="left")
        names = {t["theme_id"]: t["theme_name"] for t in r["themes"]}
        d["theme"] = d["theme_id"].map(names).fillna("Unassigned / outlier")
    else:
        d["sentiment_label"], d["theme"], d["theme_id"] = None, None, None
    d = d[d["product_name"].isin(f_apps) & d["source"].isin(f_src)]
    d = d[d["sentiment_label"].isin(f_sent) | d["sentiment_label"].isna()]
    if f_dates and len(f_dates) == 2:
        dd = pd.to_datetime(d["review_date"], errors="coerce", utc=True).dt.date
        d = d[(dd.isna()) | ((dd >= f_dates[0]) & (dd <= f_dates[1]))]
    return d


st.markdown('<div class="pl-hero"><div><div class="title">ProductLens</div><div class="tag">Evidence-backed '
            'product opportunities from customer feedback, and a measured comparison of specialized ML, '
            'local LLMs and frontier LLMs.</div></div></div>', unsafe_allow_html=True)
tabs = st.tabs(["Research Studio", "Overview", "Feedback Explorer", "Product Opportunities", "AI Benchmark Lab"])


# ================================================================== 1. RESEARCH STUDIO
with tabs[0]:
    from src.instrumentation import hardware_info, hf_model_size_mb
    from src.models.local_llm import OllamaLLM

    manifest = json.loads(C.EXPERIMENT_MANIFEST.read_text()) if C.EXPERIMENT_MANIFEST.exists() else {}
    n_by_app = df_all["product_name"].value_counts() if len(df_all) else pd.Series(dtype=int)
    kpi_row([("Reviews in dataset", f"{len(df_all):,}", choice.split(":")[0]),
             ("Applications", len(apps), ", ".join(apps)[:48]),
             ("Pipelines with results", len(avail), " · ".join(avail) or "none yet"),
             ("Human labels", f"{len(json.loads(C.HUMAN_LABELS.read_text())) if C.HUMAN_LABELS.exists() else 0}/30",
              "independent reference set", "rgba(52,211,153,.18)")])

    c1, c2 = st.columns([1.25, 1])
    with c1:
        section("Data collection")
        if kind == "real" and manifest:
            rows = [{"App": v["product_name"], "Package": v["google_play_id"], "Fetched": v["raw_fetched"],
                     "After cleaning": v["after_cleaning"], "Selected": v["selected"], "Target": v["target"],
                     "Oldest": str(v["date_min"])[:10], "Newest": str(v["date_max"])[:10]}
                    for v in manifest["apps"].values()]
            table(pd.DataFrame(rows))
            st.markdown(f'<div class="pl-note">Source: {esc(manifest.get("source", ""))}. Selection: '
                        f'{esc(manifest.get("selection", ""))} Collected {esc(manifest.get("collected_at", ""))}. '
                        f'Apple App Store RSS: {esc(manifest.get("apple_app_store_rss_status", ""))}</div>',
                        unsafe_allow_html=True)
            with st.expander("Refresh collection (overwrites the frozen experiment dataset)"):
                st.warning("Refreshing changes the experiment inputs. Saved predictions and human labels refer to "
                           "the current dataset and would no longer match.")
                if st.checkbox("I understand; re-collect from Google Play") and st.button("Re-collect now"):
                    ph = st.empty()
                    ph.markdown(working("Collecting public reviews from Google Play"), unsafe_allow_html=True)
                    out = subprocess.run([sys.executable, "scripts/collect_reviews.py", "--refresh"], cwd=ROOT,
                                         capture_output=True, text=True)
                    ph.empty()
                    st.code(out.stdout[-2000:] or out.stderr[-2000:])
        elif kind == "synthetic":
            st.info("Synthetic demonstration data for trying the interface. It is never used in experimental results.")
        section("Upload customer feedback (CSV)")
        up = st.file_uploader("CSV with one feedback item per row", type=["csv"])
        if up is not None:
            from src.data_processing import detect_columns, from_uploaded_csv
            from src.sources.csv_source import read_uploaded

            raw = read_uploaded(up.getvalue())
            st.caption(f"{len(raw):,} rows · columns: {', '.join(map(str, raw.columns))}")
            guess = detect_columns(raw)
            cols = [None] + list(raw.columns)
            m = {}
            mc = st.columns(5)
            for i, (field, lab) in enumerate([("text", "Feedback text*"), ("rating", "Star rating"),
                                              ("date", "Date"), ("title", "Title"), ("id", "Review id")]):
                m[field] = mc[i].selectbox(lab, cols, index=cols.index(guess[field]) if guess[field] in cols else 0,
                                           key=f"map_{field}")
            pname = st.text_input("Product name", value=Path(up.name).stem)
            pcat = st.text_input("Product category", value="Unspecified")
            if st.button("Import dataset", type="primary", disabled=not m["text"]):
                norm = from_uploaded_csv(raw, m, pname, pcat)
                new = D.save_upload(norm, pname)
                st.success(f"Imported {len(norm):,} records after cleaning/deduplication as '{new}'. Select it in "
                           "the sidebar.")
        if kind != "real" and len(df_all):
            section("Analyze this dataset")
            run_p = st.multiselect("Pipelines", ["A", "B", "C"], default=["A"], key="an_pipes",
                                   format_func=lambda k: C.PIPELINES[k])
            if "C" in run_p and not (api_key() and SS.hosted_authorized):
                st.caption("Pipeline C needs an API key and hosted authorization (right panel).")
            if st.button("Run analysis", type="primary"):
                for k in run_p:
                    ph = st.empty()
                    ph.markdown(working(f"Pipeline {k}: {C.PIPELINE_SHORT[k]} analyzing {len(df_all)} reviews"),
                                unsafe_allow_html=True)
                    try:
                        from src.models.hosted_llm import SpendGuard

                        info = D.analyze(choice, df_all, k, log=lambda s: None, api_key=api_key(),
                                         authorized=SS.hosted_authorized,
                                         guard=SpendGuard(limit_usd=SS.spend_limit), model=SS.claude_model)
                        ph.success(f"Pipeline {k} finished in {sum(info['timings'].values()):.1f}s")
                    except Exception as exc:
                        ph.error(f"Pipeline {k} failed: {exc}")
                st.rerun()

    with c2:
        section("Models & hardware")
        hw = st.cache_data(show_spinner=False)(hardware_info)()
        ol = OllamaLLM()
        ok_ol, why_ol = ol.available()
        model_rows = [
            {"Pipeline": "A", "Model": C.SENTIMENT_MODEL, "Status": "cached" if hf_model_size_mb(C.SENTIMENT_MODEL)
             else "downloads on first run", "Size MB": hf_model_size_mb(C.SENTIMENT_MODEL)},
            {"Pipeline": "A", "Model": C.EMBEDDING_MODEL, "Status": "cached" if hf_model_size_mb(C.EMBEDDING_MODEL)
             else "downloads on first run", "Size MB": hf_model_size_mb(C.EMBEDDING_MODEL)},
            {"Pipeline": "B", "Model": f"{C.OLLAMA_MODEL} (Ollama)", "Status": "ready" if ok_ol else why_ol,
             "Size MB": round((ol.model_info().get("size_bytes") or 0) / 2**20) or None},
            {"Pipeline": "C", "Model": SS.claude_model, "Status": "key set" if api_key() else "no API key",
             "Size MB": None}]
        table(pd.DataFrame(model_rows))
        st.markdown(f'<div class="pl-note">{esc(hw.get("cpu", ""))} · {hw.get("cpu_logical_cores")} threads · '
                    f'{hw.get("ram_gb")} GB RAM · GPU: {esc(hw.get("gpu", "none"))} '
                    f'{hw.get("gpu_vram_gb", "")} GB · CUDA {hw.get("cuda_version", "n/a")} · '
                    f'{esc(hw.get("os", ""))}</div>', unsafe_allow_html=True)

        section("Hosted model (Anthropic) configuration")
        key_in = st.text_input("Anthropic API key (session only, never saved or logged)", type="password",
                               value="", placeholder="uses ANTHROPIC_API_KEY from .env if left blank")
        if key_in:
            SS.api_key = key_in
        st.markdown(badge("API key available" if api_key() else "No API key", "real" if api_key() else "pending"),
                    unsafe_allow_html=True)
        SS.claude_model = st.text_input("Claude model id", value=SS.claude_model,
                                        help=f"Verified {C.PRICING_DATE}: claude-sonnet-5-5")
        pr = C.CLAUDE_PRICING.get(SS.claude_model, {"input": 0.0, "output": 0.0})
        pc = st.columns(3)
        pin = pc[0].number_input("Input $/1M tok", value=float(pr["input"]), step=0.1)
        pout = pc[1].number_input("Output $/1M tok", value=float(pr["output"]), step=0.5)
        SS.spend_limit = pc[2].number_input("Spend limit $", value=float(SS.spend_limit), step=0.5, min_value=0.0)
        C.CLAUDE_PRICING[SS.claude_model] = {**pr, "input": pin, "output": pout}
        st.caption(f"Pricing verified {C.PRICING_DATE}. The spend limit is an application guardrail, not a "
                   "provider billing cap.")
        st.markdown('<div class="pl-card" style="font-size:.85rem"><b>Privacy notice.</b> Running Pipeline C or the '
                    'hybrid analysis sends review text (no reviewer names) to Anthropic\'s API. Review text is '
                    'treated as untrusted data and wrapped so it cannot override instructions.</div>',
                    unsafe_allow_html=True)
        SS.hosted_authorized = st.checkbox("I authorize sending feedback text to Anthropic for this session",
                                           value=SS.hosted_authorized)

    section("Benchmark execution")
    b1, b2 = st.columns([1, 1.4])
    with b1:
        mode = st.radio("Configuration", ["quick", "full"], horizontal=True,
                        format_func=lambda m: {"quick": "Quick test (30 labeled reviews, 1 trial)",
                                               "full": "Full experiment (100/300/900, repeated trials)"}[m])
        bpipes = st.multiselect("Pipelines to run", ["A", "B", "C"], default=["A", "B"],
                                format_func=lambda k: C.PIPELINES[k], key="bench_pipes")
        trials = st.number_input("Trials", 1, 10, 1 if mode == "quick" else 5)
        if "C" in bpipes and len(df_all) and kind == "real":
            from src.benchmarking import estimate_hosted_cost

            sizes = C.QUICK_CONFIG.sample_sizes if mode == "quick" else C.FULL_CONFIG.sample_sizes
            est = estimate_hosted_cost(df_all, sizes, int(trials), SS.claude_model)
            st.markdown(f"Estimated hosted cost: **${est['estimated_total_usd']:.2f}** (limit ${SS.spend_limit:.2f}). "
                        "Actual billed tokens are recorded per call.")
        can = kind == "real" and not ("C" in bpipes and not (api_key() and SS.hosted_authorized))
        if st.button("Launch benchmark", type="primary", disabled=not can):
            log_path = C.BENCH_DIR / "ui_run.log"
            args = [sys.executable, "scripts/run_benchmark.py", "--mode", mode, "--pipelines", *bpipes,
                    "--trials", str(int(trials)), "--spend-limit", str(SS.spend_limit)]
            if "C" in bpipes:
                args.append("--authorize-hosted")
            env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PRODUCTLENS_CLAUDE_MODEL": SS.claude_model}
            if api_key():
                env["ANTHROPIC_API_KEY"] = api_key()  # passed via environment only, never on the command line
            proc = subprocess.Popen(args, cwd=ROOT, env=env, stdout=open(log_path, "w", encoding="utf-8"),
                                    stderr=subprocess.STDOUT)
            SS.bench_pid = proc.pid
        st.caption("CLI equivalent: `python scripts/run_benchmark.py --mode full --pipelines A B C "
                   "--authorize-hosted --spend-limit 5`")
    with b2:
        log_path = C.BENCH_DIR / "ui_run.log"
        running = False
        if SS.get("bench_pid"):
            import psutil

            running = psutil.pid_exists(SS.bench_pid) and psutil.Process(SS.bench_pid).status() != "zombie"
        if running:
            st.markdown(working("Benchmark running (models loading / inference in progress)"), unsafe_allow_html=True)
            st.button("Refresh status")
        if log_path.exists():
            lines = [ln for ln in log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                     if ln.strip() and "it/s]" not in ln]
            st.code("\n".join(lines[-14:]) or "(no output yet)", language="text")


# ================================================================== 2. OVERVIEW
with tabs[1]:
    d = themed_frame(pipe_sel)
    if not len(df_all):
        st.info("No dataset loaded. Collect or upload data in Research Studio.")
    elif pipe_sel not in results:
        st.info("No analysis results for this dataset yet. Run a pipeline in Research Studio.")
    else:
        r = results[pipe_sel]
        st.markdown(pipeline_chip(pipe_sel) + (badge("quick-run results (30 reviews)", "pending")
                                               if r.get("partial") else ""), unsafe_allow_html=True)
        labelled = d.dropna(subset=["sentiment_label"])
        n_themes = d.loc[d["theme"] != "Unassigned / outlier", "theme"].nunique()
        kpi_row([("Reviews (filtered)", f"{len(d):,}", f"of {len(df_all):,}"),
                 ("Applications", d["product_name"].nunique(), ""),
                 ("Negative feedback", pct((labelled["sentiment_label"] == "negative").mean()),
                  f"{(labelled['sentiment_label'] == 'negative').sum()} reviews", "rgba(248,113,113,.18)"),
                 ("Themes discovered", n_themes, f"{pct((d['theme'] == 'Unassigned / outlier').mean())} unassigned",
                  "rgba(167,139,250,.18)")])
        o1, o2 = st.columns([1, 1.6])
        with o1:
            show(ch.donut(labelled["sentiment_label"].value_counts().reindex(list(C.SENTIMENT_LABELS)).dropna(),
                          "Sentiment distribution"))
        with o2:
            show(ch.sentiment_stack(labelled, "product_name", "Sentiment by application"))
        tf = d[d["theme"] != "Unassigned / outlier"].groupby(["product_name", "theme"]).size().reset_index(name="n") \
            .sort_values("n", ascending=False).head(20)
        o3, o4 = st.columns(2)
        with o3:
            show(ch.bars((tf["product_name"].str.slice(0, 8) + " · " + tf["theme"].str.slice(0, 40)).tolist(),
                         tf["n"].tolist(), "Theme frequency (top 20)", C.PIPELINE_COLORS[pipe_sel],
                         xtitle="Reviews", horizontal=True))
        with o4:
            top = labelled[labelled["theme"].isin(tf["theme"].head(12))]
            if len(top):
                show(ch.sentiment_stack(top.assign(theme=top["theme"].str.slice(0, 40)), "theme",
                                        "Sentiment by theme (top 12)"))
        if labelled["review_date"].notna().any():
            show(ch.trend(labelled, "Review volume and sentiment over time (weekly)"))
            st.caption("Review dates reflect the newest-review collection window per app, so trends mostly show "
                       "collection timing, not long-run product trajectories.")


# ================================================================== 3. FEEDBACK EXPLORER (+ labeling mode)
with tabs[2]:
    from src import labeling

    label_mode = st.toggle("Human labeling mode (hides all model predictions and star ratings)")
    if label_mode:
        if kind != "real":
            st.info("Human labeling applies to the research dataset only.")
        else:
            sample = labeling.ensure_sample(df_all)
            labels = labeling.load_labels()
            done = sum(1 for f in sample["feedback_id"] if f in labels)
            st.progress(done / len(sample), text=f"{done} of {len(sample)} reviews labeled (saved automatically)")
            with st.expander("Labeling guidelines", expanded=done == 0):
                st.markdown("""
- **Positive**: primarily expresses satisfaction, approval or appreciation.
- **Negative**: primarily expresses dissatisfaction, frustration or criticism.
- **Neutral**: primarily factual, informational, balanced, or no clearly dominant sentiment.
- **Mixed** feedback: choose the dominant overall sentiment if reasonably clear; otherwise neutral.
- **Feature requests**: label by the sentiment expressed, not automatically negative.
- Label from the text alone. Model predictions, ratings and other labels are hidden on purpose.""")
            if done == len(sample):
                st.success("All 30 labels saved. Accuracy metrics in the Benchmark Lab now use them; regenerate "
                           "reports with `python scripts/generate_report.py`.")
            i = min(SS.label_idx, len(sample) - 1)
            row = sample.iloc[i]
            cur = labels.get(row["feedback_id"], {}).get("label")
            st.markdown(f'<div class="pl-card"><div class="pl-note">Review {i + 1} of {len(sample)} · '
                        f'{esc(row["product_name"])}</div><div style="font-size:1.08rem;line-height:1.6;margin-top:8px">'
                        f'{esc(row["cleaned_feedback_text"])}</div>'
                        f'<div class="pl-note" style="margin-top:10px">Your label: '
                        f'<b>{esc(cur) if cur else "not yet labeled"}</b></div></div>', unsafe_allow_html=True)
            bc = st.columns([1, 1, 1, .3, .7, .7])
            for j, lab in enumerate(C.SENTIMENT_LABELS):
                if bc[j].button(lab.capitalize(), key=f"lab_{lab}", type="primary" if cur == lab else "secondary",
                                width="stretch"):
                    labeling.save_label(row["feedback_id"], lab)
                    SS.label_idx = min(i + 1, len(sample) - 1)
                    st.rerun()
            if bc[4].button("◀ Previous", width="stretch", disabled=i == 0):
                SS.label_idx = i - 1
                st.rerun()
            if bc[5].button("Next ▶", width="stretch", disabled=i >= len(sample) - 1):
                SS.label_idx = i + 1
                st.rerun()
            nxt = [k for k, f in enumerate(sample["feedback_id"]) if f not in labels]
            if nxt and st.button(f"Jump to next unlabeled (#{nxt[0] + 1})"):
                SS.label_idx = nxt[0]
                st.rerun()
    elif not len(df_all):
        st.info("No dataset loaded.")
    else:
        d = df_all.copy()
        for k, r in results.items():
            names = {t["theme_id"]: t["theme_name"] for t in r["themes"]}
            p = r["predictions"].merge(r["assignments"], on="feedback_id", how="left")
            p[f"theme_{k}"] = p["theme_id"].map(names).fillna("unassigned")
            p = p.rename(columns={"sentiment_label": f"sentiment_{k}", "confidence": f"conf_{k}"})
            keep = ["feedback_id", f"sentiment_{k}", f"theme_{k}"] + ([f"conf_{k}"] if k == "A" else [])
            d = d.merge(p[keep], on="feedback_id", how="left")
        hl = labeling.labels_frame()
        d = d.merge(hl, on="feedback_id", how="left")
        e1, e2, e3 = st.columns([2, 1, 1])
        q = e1.text_input("Search feedback text", placeholder="e.g. subscription, login, crash")
        only_dis = e2.toggle("Only model disagreements", disabled=len(results) < 2)
        only_h = e3.toggle("Only human-labeled")
        v = d[d["product_name"].isin(f_apps) & d["source"].isin(f_src)]
        if q:
            v = v[v["cleaned_feedback_text"].str.contains(q, case=False, na=False, regex=False)]
        scols = [c for c in v.columns if c.startswith("sentiment_")]
        if only_dis and len(scols) >= 2:
            v = v[v[scols].nunique(axis=1, dropna=False) > 1]
        if only_h:
            v = v[v["human_label"].notna()]
        show_cols = ["product_name", "cleaned_feedback_text", "source", "review_date", "star_rating", *scols,
                     *[c for c in v.columns if c.startswith("conf_")], *[c for c in v.columns if c.startswith("theme_")],
                     "human_label"]
        st.caption(f"{len(v):,} reviews shown. Model agreement on unlabeled reviews is not accuracy.")
        table(v[show_cols].rename(columns={"cleaned_feedback_text": "review", "product_name": "app"}), height=520,
              column_config={"review": st.column_config.TextColumn(width="large"),
                             "conf_A": st.column_config.ProgressColumn("RoBERTa score", min_value=0, max_value=1,
                                                                       format="%.2f",
                                                                       help="Softmax score, not a calibrated "
                                                                            "probability of correctness")})
        st.download_button("Export filtered rows (CSV)", v[show_cols].to_csv(index=False).encode("utf-8"),
                           "productlens_feedback.csv", "text/csv")


# ================================================================== 4. PRODUCT OPPORTUNITIES
with tabs[3]:
    from src.opportunities import compute_components, score, sensitivity

    if not results:
        st.info("No analysis results yet.")
    else:
        st.markdown('<div class="pl-card" style="font-size:.86rem"><b>How to read this.</b> The Opportunity Signal '
                    'Score (0-100) combines theme frequency, negative-sentiment prevalence and recency, computed '
                    'deterministically per app. <b>The default weights (50/35/15) are heuristic assumptions, not '
                    'empirically validated coefficients.</b> It is a discovery proxy for deciding what to investigate, '
                    'not RICE and not a business-impact estimate. Public reviews over-represent vocal customers.</div>',
                    unsafe_allow_html=True)
        p1, p2 = st.columns([1, 2])
        with p1:
            opp_pipe = st.selectbox("Pipeline", avail, format_func=lambda k: C.PIPELINES[k], key="opp_pipe")
            app_ids = sorted(df_all["product_id"].unique())
            app_names = dict(zip(df_all["product_id"], df_all["product_name"]))
            opp_app = st.selectbox("Application", app_ids, format_func=lambda a: app_names[a])
            with st.expander("Adjust weights"):
                wf = st.slider("Frequency", 0.0, 1.0, SS.weights["frequency"], .05)
                wn = st.slider("Negativity", 0.0, 1.0, SS.weights["negativity"], .05)
                wr = st.slider("Recency", 0.0, 1.0, SS.weights["recency"], .05)
                if wf + wn + wr == 0:
                    st.error("At least one weight must be positive.")
                    wf = 0.5
                SS.weights = {"frequency": wf, "negativity": wn, "recency": wr}
                if st.button("Reset to baseline"):
                    SS.weights = dict(C.DEFAULT_WEIGHTS)
                    st.rerun()
        r = results[opp_pipe]
        app_df = df_all[df_all["product_id"] == opp_app]
        themes = [t for t in r["themes"] if t.get("product_id", opp_app) == opp_app and
                  set(t["associated_feedback_ids"]) & set(app_df["feedback_id"])]
        comp = compute_components(app_df, r["assignments"], r["predictions"], themes)
        if comp.empty:
            st.warning("No themes for this app/pipeline (all reviews unassigned or too few reviews).")
        else:
            ranked = score(comp, SS.weights)
            w = ranked.attrs["weights_used"]
            with p2:
                kpi_row([("Themes ranked", len(ranked), app_names[opp_app]),
                         ("Top score", f"{ranked['score'].iloc[0]:.1f}", str(ranked["theme_name"].iloc[0])[:40],
                          "rgba(245,158,11,.18)"),
                         ("Unassigned reviews", pct(comp.attrs["unassigned_share"]), "excluded from ranking"),
                         ("Weights used", f"{w['frequency']:.2f}/{w['negativity']:.2f}/{w['recency']:.2f}",
                          "freq / neg / recency" + ("" if comp.attrs["has_dates"] else " (no dates: redistributed)"))])
            show(ch.score_components(ranked.head(10), w, f"Opportunity ranking · {app_names[opp_app]} · "
                                                          f"{C.PIPELINE_SHORT[opp_pipe]}"))
            tmeta = {t["theme_id"]: t for t in themes}
            by_id = app_df.set_index("feedback_id")
            from src.hybrid import load_hybrid

            hyb = load_hybrid(opp_pipe, opp_app) or {}
            hyb_by = {h["theme_id"]: h for h in hyb.get("themes", [])}
            for _, row in ranked.head(8).iterrows():
                t = tmeta[row["theme_id"]]
                with st.expander(f"#{int(row['rank'])}  {row['theme_name']}  ·  score {row['score']:.1f}"):
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Reviews", int(row["n_reviews"]), f"{row['share']:.1%} of app")
                    m2.metric("Negative", pct(row["negativity"]), f"{row['n_negative']} neg / {row['n_neutral']} neu / "
                                                                  f"{row['n_positive']} pos", delta_color="off")
                    m3.metric("Recency index", "n/a" if pd.isna(row["recency"]) else f"{row['recency']:.2f}",
                              "share in newest quartile (0.25 = no trend)", delta_color="off")
                    m4.metric("Frequency component", f"{row['frequency']:.2f}", "relative to largest theme",
                              delta_color="off")
                    st.markdown("**Observed evidence** (verbatim, " + ("statistical cluster" if opp_pipe == "A" else
                                                                       "model-assigned theme") + ")")
                    ev = list(dict.fromkeys(t.get("representative_feedback_ids", []) + t["associated_feedback_ids"]))
                    for fid in ev[:4]:
                        if fid in by_id.index:
                            rr = by_id.loc[fid]
                            st.markdown(f'<div class="pl-quote">{esc(rr["cleaned_feedback_text"][:600])}'
                                        f'<div class="pl-note">{esc(rr["source"])} · {esc(str(rr["review_date"])[:10])}'
                                        f' · id {esc(fid)}</div></div>', unsafe_allow_html=True)
                    st.markdown(f"**Keywords:** {', '.join(t.get('keywords', [])) or 'n/a'}  \n"
                                f"**Theme description:** {t.get('theme_description', '')}")
                    st.caption(f"Supporting feedback ids ({len(t['associated_feedback_ids'])}): "
                               + ", ".join(t["associated_feedback_ids"][:40]))
                    h = hyb_by.get(row["theme_id"])
                    if h and h.get("brief"):
                        b = h["brief"]
                        st.markdown(badge(f"HYBRID · interpreted by {hyb.get('interpreter')}", "proj"),
                                    unsafe_allow_html=True)
                        st.markdown(f"**Inferred problem:** {b['inferred_problem']}  \n"
                                    f"**Proposed improvement (unvalidated):** {b['proposed_improvement']}  \n"
                                    f"**Assumptions:** " + "; ".join(b["assumptions"]) + "  \n"
                                    f"**Validation steps:** " + "; ".join(b["validation_steps"]))
                    else:
                        st.markdown("**Validation steps (generic):** interview 5 to 8 affected users; check product "
                                    "analytics for the behavior described; size the affected segment before "
                                    "committing roadmap time.  \n**Assumption:** public reviewers reflect a meaningful "
                                    "customer segment.")
            if opp_pipe == "A":
                st.markdown("Pipeline A output is extractive (clusters, keywords, quotes), not a reasoned "
                            "recommendation. Optional hybrid analysis lets Claude interpret these clusters; it is kept "
                            "separate from the independent benchmark.")
                if st.button("Run hybrid interpretation with Claude (top 5 themes)",
                             disabled=not (api_key() and SS.hosted_authorized)):
                    from src.hybrid import interpret
                    from src.models.hosted_llm import ClaudeLLM, SpendGuard

                    ph = st.empty()
                    ph.markdown(working("Claude is interpreting Pipeline A clusters"), unsafe_allow_html=True)
                    llm = ClaudeLLM(model=SS.claude_model, api_key=api_key(), authorized=True,
                                    guard=SpendGuard(limit_usd=SS.spend_limit))
                    out = interpret(llm, app_df, ranked.to_dict("records"), themes, "A")
                    ph.success(f"Hybrid briefs saved (est. ${out['usage']['cost_usd']:.4f}).")
                    st.rerun()

            # ---- sensitivity analysis
            section("Weighting sensitivity analysis")
            sens, ssum = sensitivity(comp)
            scen = list(C.SENSITIVITY_SCENARIOS)
            s1, s2 = st.columns([1.3, 1])
            with s1:
                show(ch.rank_bump(sens, scen, "Rank of each opportunity under five weighting scenarios"))
            with s2:
                sc = pd.DataFrame(C.SENSITIVITY_SCENARIOS).T.round(2)
                sc.columns = ["frequency", "negativity", "recency"]
                st.caption("Scenarios (weights)")
                table(sc.reset_index().rename(columns={"index": "scenario"}))
                corr = ssum.get("rank_correlation_vs_baseline", {})
                st.markdown(f"- Mean rank range across scenarios: **{ssum.get('mean_rank_range')}** "
                            f"(max {ssum.get('max_rank_range')})\n"
                            f"- Top-3 in every scenario: **{', '.join(ssum.get('stable_leaders', [])) or 'none'}**\n"
                            + "".join(f"- Spearman rho vs baseline, {k}: {v['spearman_rho']}\n" for k, v in corr.items()))
            table(sens[["theme_name", *scen, "avg_rank", "rank_range", "top3_count", "top3_share"]])
            st.caption("Ranking stability shows robustness to weighting assumptions only. It is not evidence of "
                       "business impact.")

            # ---- side by side
            section("Side-by-side: top opportunities by pipeline")
            cols = st.columns(len(avail))
            for col, k in zip(cols, avail):
                rk = results[k]
                th = [t for t in rk["themes"] if t.get("product_id", opp_app) == opp_app and
                      set(t["associated_feedback_ids"]) & set(app_df["feedback_id"])]
                cp = compute_components(app_df, rk["assignments"], rk["predictions"], th)
                with col:
                    st.markdown(pipeline_chip(k), unsafe_allow_html=True)
                    if cp.empty:
                        st.caption("no themes")
                        continue
                    sk = score(cp, SS.weights).head(5)
                    for _, rr in sk.iterrows():
                        st.markdown(f'<div class="pl-quote"><b>{int(rr["rank"])}. {esc(rr["theme_name"])}</b>'
                                    f'<div class="pl-note">score {rr["score"]:.1f} · {int(rr["n_reviews"])} reviews · '
                                    f'{pct(rr["negativity"])} negative</div></div>', unsafe_allow_html=True)


# ================================================================== 5. AI BENCHMARK LAB
with tabs[4]:
    if kind != "real":
        st.info("The benchmark lab reports the controlled experiment on the research dataset.")
    else:
        with st.expander("Local compute cost assumptions (assumed, not measured)"):
            SS.watts = st.number_input("Average power draw under load (W)", 10.0, 1000.0, float(SS.watts), 10.0)
            SS.usd_kwh = st.number_input("Electricity price (USD/kWh)", 0.01, 1.0, float(SS.usd_kwh), 0.01)
        res = D.cached_results(D.files_signature(), SS.watts, SS.usd_kwh, json.dumps(C.DEFAULT_WEIGHTS))
        he = res.get("human_eval", {}) or {}
        ov = he.get("overall", {})
        hum = res.get("human", {})
        tt = pd.DataFrame(res.get("timing", []))
        n_lab = hum.get("n_labeled", 0)
        best = max(ov, key=lambda k: ov[k]["accuracy"]) if ov else None
        fastest = tt[tt["sample_size"] == tt["sample_size"].max()].sort_values("median_throughput").iloc[-1] \
            if len(tt) else None
        kpi_row([("Human labels", f"{n_lab}/30", "pending: accuracy not final" if n_lab < 30 else "complete",
                  "rgba(52,211,153,.18)"),
                 ("Highest accuracy", f"{ov[best]['accuracy']:.0%}" if best else "pending",
                  C.PIPELINE_SHORT.get(best, "needs labels")),
                 ("Fastest pipeline", f"{fastest['median_throughput']:.1f}/s" if fastest is not None else "pending",
                  C.PIPELINE_SHORT.get(fastest["pipeline"], "") if fastest is not None else "no full runs yet"),
                 ("Benchmark API spend", f"${res.get('hosted_spend_total_usd') or 0:.2f}", "estimated from billed tokens",
                  "rgba(245,158,11,.18)")])
        if n_lab < 30:
            st.markdown(badge(f"ACCURACY PENDING: {n_lab} of 30 human labels", "pending") +
                        " Accuracy, confidence intervals and significance tests appear once labels exist. Use "
                        "Feedback Explorer → Human labeling mode.", unsafe_allow_html=True)
        if res.get("uncompleted"):
            st.warning(f"{len(res['uncompleted'])} planned trials were not completed: "
                       + "; ".join(f"{u['pipeline']} n={u['sample_size']} t={u['trial']} ({u['reason']})"
                                   for u in res["uncompleted"][:6]))

        section("Level 1 · Overall model comparison")
        rows = []
        for k in ("A", "B", "C"):
            row = {"Pipeline": C.PIPELINES[k]}
            if k in ov:
                row.update({"Accuracy": f"{ov[k]['accuracy']:.1%}", "95% CI": f"{ov[k]['ci_low']:.0%} to "
                                                                             f"{ov[k]['ci_high']:.0%}",
                            "Macro F1": f"{ov[k]['macro_f1']:.3f}", "Failed": ov[k]["failed_predictions"]})
            g = tt[(tt["pipeline"] == k)] if len(tt) else pd.DataFrame()
            if len(g):
                big = g.sort_values("sample_size").iloc[-1]
                row.update({"Median time @n": f"{big['median_s']:.1f}s @ {int(big['sample_size'])}",
                            "Throughput (rev/s)": f"{big['median_throughput']:.2f}",
                            "Load time (s)": big["model_loading_s"],
                            "API $/1k reviews": f"{1000 * res['costs'][k]['api_usd_per_review']:.3f}"
                            if k in res.get("costs", {}) else ""})
            rows.append(row)
        table(pd.DataFrame(rows))

        l1, l2 = st.columns(2)
        with l1:
            if ov:
                show(ch.accuracy_ci(ov))
            else:
                card("Accuracy", '<span class="pl-note">Pending human labels.</span>')
        with l2:
            ag = {k: v for k, v in res.get("agreement", {}).items() if " vs " in k}
            if ag:
                show(ch.bars(list(ag), [100 * v["agreement"] for v in ag.values()],
                             f"Pairwise agreement on all reviews (not accuracy) · {res.get('n_disagreements', 0)} "
                             "reviews with any disagreement", "#94A3B8", ytitle="Agreement (%)",
                             text=[f"{100 * v['agreement']:.0f}% · κ {v['cohen_kappa']:.2f}" for v in ag.values()]))
        if ov:
            cms = st.columns(len(ov))
            for col, k in zip(cms, sorted(ov)):
                cm = ov[k]["confusion_matrix"]
                with col:
                    show(ch.confusion(cm["matrix"], cm["labels"], cm["pred_labels"], C.PIPELINE_SHORT[k],
                                      C.PIPELINE_COLORS[k]))
            pc = pd.DataFrame([{"Pipeline": k, "Class": c, **{m: round(v[m], 3) for m in ("precision", "recall", "f1")},
                                "Support": v["support"]} for k in sorted(ov) for c, v in ov[k]["per_class"].items()])
            with st.expander("Per-class precision / recall / F1"):
                table(pc)

            section("Statistical significance (exact McNemar, Holm-corrected, α = 0.05)")
            sig = pd.DataFrame([{"Comparison": s["pair"], "Paired n": s["n"], "Discordant": s["discordant"],
                                 "A-only correct": s["a_only_correct"], "B-only correct": s["b_only_correct"],
                                 "Exact p": round(s["p_value"], 4), "Holm p": round(s["p_holm"], 4),
                                 "Significant": "yes" if s["significant_holm"] else "no"} for s in he["significance"]])
            boot = {b["pair"]: b for b in he.get("bootstrap", [])}
            if len(sig):
                sig["Accuracy diff (pp)"] = [round(100 * boot[p]["diff"], 1) for p in sig["Comparison"]]
                sig["95% bootstrap CI (pp)"] = [f"{100 * boot[p]['lo']:.0f} to {100 * boot[p]['hi']:.0f}"
                                                for p in sig["Comparison"]]
                table(sig)
            st.caption(f"n = {n_lab} human labels gives low power: only large differences can reach significance, and "
                       "a non-significant result does not show the pipelines are equivalent.")

        section("Latency, throughput & scalability (warm trials; model loading excluded)")
        if len(tt):
            from src.benchmarking import load_runs

            runs = load_runs()
            fr = runs[(runs["config"] == "full") & (~runs["budget_hit"].astype(bool))]
            t1, t2 = st.columns(2)
            with t1:
                show(ch.by_pipeline_bar(tt, "sample_size", "median_throughput", "Throughput (median, min-max)",
                                        "Reviews per second (log)", log=True, err_lo="min_throughput",
                                        err_hi="max_throughput"))
            with t2:
                show(ch.scaling(tt, "Processing time vs sample size (median, min-max band)"))
            t3, t4 = st.columns(2)
            with t3:
                show(ch.trials_strip(fr, "Repeated trial distribution"))
            with t4:
                if res.get("costs"):
                    show(ch.cost_curve(res["costs"], "Marginal cost vs workload (projected)"))
            table(tt.rename(columns={"sample_size": "n"}))
            st.caption("Five aggregate trials do not support tail-latency (P95) claims. Timings are specific to this "
                       "hardware and its thermal state.")
            st_tab = pd.DataFrame(res.get("stages", []))
            if len(st_tab):
                with st.expander("Stage timings (median seconds)"):
                    table(st_tab)
        else:
            st.info("No full benchmark runs yet. Launch one in Research Studio or run "
                    "`python scripts/run_benchmark.py --mode full`.")

        section("Cost & resources")
        c1, c2 = st.columns(2)
        with c1:
            if res.get("costs"):
                crow = []
                for k, v in res["costs"].items():
                    crow.append({"Pipeline": C.PIPELINE_SHORT[k],
                                 "Type": "API (measured tokens × list price)" if k == "C" else
                                 "Electricity (assumed power)",
                                 **{f"$ {n}": v["api_projection" if k == "C" else "electricity_projection_assumed"][n]
                                    for n in ("per_1", "per_100", "per_1,000", "per_10,000", "per_100,000")}})
                table(pd.DataFrame(crow))
                st.caption("Per 10k / 100k are linear extrapolations, not measurements. Local pipelines have no "
                           "per-token charges, but hardware, power and maintenance are not free.")
        with c2:
            rs = pd.DataFrame(res.get("resources", []))
            if len(rs):
                table(rs)
                st.caption("Pipeline B memory includes the separate Ollama processes. GPU memory is device-wide. "
                           "Claude's provider-side resources are not observable.")
        rel = pd.DataFrame(res.get("reliability", []))
        if len(rel):
            with st.expander("Reliability & output consistency"):
                table(rel)
                st.json(res.get("consistency", {}))

        section("Theme discovery comparison")
        tdesc = res.get("theme_descriptives", {})
        if tdesc:
            trow = [{"Pipeline": C.PIPELINE_SHORT[k], "App": a, "Themes": v["n_themes"], "Coverage": pct(v["coverage"]),
                     "Unassigned": pct(v["unassigned_pct"]), "Median size": v["median_theme_size"],
                     "Largest share": pct(v["largest_theme_share"])} for k, apps_ in tdesc.items()
                    for a, v in apps_.items()]
            table(pd.DataFrame(trow))
            tag = res.get("theme_agreement", {})
            if tag:
                table(pd.DataFrame([{"App": a, "Pair": p, "ARI (all, incl. unassigned)": round(v["ari_all"], 3),
                                     "NMI": round(v["nmi_all"], 3), "ARI (both assigned)":
                                         None if v["ari_both_assigned"] is None else round(v["ari_both_assigned"], 3)}
                                    for a, pairs in tag.items() for p, v in pairs.items()]))
                st.caption("Adjusted Rand Index measures how similarly two pipelines group the same reviews. "
                           "It is agreement, not correctness: no reference topic annotation exists.")

        section("Hypotheses (evidence classification)")
        for h, v in res.get("hypotheses", {}).items():
            kind_b = {"Supported": "real", "Not supported": "syn", "Inconclusive": "proj"}.get(v["status"].split(" (")[0],
                                                                                              "pending")
            st.markdown(f'{badge(h + " · " + v["status"], kind_b)} <span class="pl-note">{esc(v["basis"])}</span>',
                        unsafe_allow_html=True)

        section("Level 2 · Application-specific results (secondary, ~10 labels per app)")
        for app, per in (he.get("by_app") or {}).items():
            with st.expander(C.APP_BY_ID[app].product_name if app in C.APP_BY_ID else app):
                table(pd.DataFrame([{"Pipeline": C.PIPELINE_SHORT[k], "n": m["n"], "Accuracy": pct(m["accuracy"]),
                                     "95% CI": f"{m['ci_low']:.0%} to {m['ci_high']:.0%}"} for k, m in per.items()]))
                dist = {k: v["by_app"].get(C.APP_BY_ID[app].product_name, {})
                        for k, v in res.get("sentiment_distribution", {}).items()}
                st.caption("Predicted sentiment mix on all reviews of this app: " +
                           " | ".join(f"{k}: " + ", ".join(f"{l} {p:.0%}" for l, p in sorted(dd.items()))
                                      for k, dd in dist.items()))

        if len(results) >= 2:
            section("Disagreement explorer")
            from src.evaluation import disagreements

            dis = disagreements({k: v["predictions"] for k, v in results.items()}, df_all)
            table(dis.drop(columns=["n_distinct"]).rename(columns={"cleaned_feedback_text": "review"}), height=300)

        section("Benchmark history & export")
        from src.benchmarking import load_runs

        runs = load_runs()
        if len(runs):
            hist = runs[["timestamp", "config", "pipeline", "sample_size", "trial_number", "total_processing_time",
                         "throughput", "estimated_api_cost", "prediction_count", "failure_count"]]
            table(hist.sort_values("timestamp", ascending=False), height=260)
            e1, e2, e3 = st.columns(3)
            e1.download_button("Benchmark runs (CSV)", runs.to_csv(index=False).encode(), "benchmark_runs.csv")
            e2.download_button("Benchmark runs (JSON)", runs.to_json(orient="records", indent=1).encode(),
                               "benchmark_runs.json")
            e3.download_button("Full results (JSON)", json.dumps(res, default=str, indent=1).encode(),
                               "productlens_results.json")
        st.caption("Reports and white-background charts: `python scripts/generate_report.py` → outputs/reports and "
                   "outputs/charts.")
