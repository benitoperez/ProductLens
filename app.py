"""ProductLens: turn customer reviews into a ranked list of what to fix (Streamlit).

Workflow: 1 Import reviews -> 2 Analyze with a model -> 3 Priorities (+ draft a Jira ticket).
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
from src import jira
from src.balanced import DEFAULT_THRESHOLD, combine
from src.ui import charts as ch
from src.ui import data as D
from src.ui.styles import badge, card, esc, inject, intro, kpi_row, lead, logo_img, pipeline_chip, section, verdict, \
    working

st.set_page_config(page_title="ProductLens", page_icon=str(Path(__file__).parent / "web" / "assets" / "logo-64.png"),
                   layout="wide", initial_sidebar_state="expanded")
inject()

ROOT = Path(__file__).resolve().parent
SS = st.session_state
for _k, _v in {"api_key": "", "hosted_authorized": False, "label_idx": 0, "weights": dict(C.DEFAULT_WEIGHTS),
               "watts": C.DEFAULT_POWER_WATTS, "usd_kwh": C.DEFAULT_ELECTRICITY_USD_PER_KWH,
               "spend_limit": C.API_SPEND_LIMIT, "claude_model": C.CLAUDE_MODEL, "draft": None,
               "created": {}}.items():
    SS.setdefault(_k, _v)

# Names shown in the app (the research reports keep their original labels)
C.PIPELINE_SHORT.update({"A": "Specialized model", "B": "Local LLM", "C": "Claude", "H": "Balanced"})
C.PIPELINE_COLORS["H"] = "#34D399"
MODES = {
    "A": ("Specialized model", "RoBERTa for sentiment, Qwen3 embeddings and HDBSCAN to group issues. "
                               "Fastest and nearly free. Runs on your computer."),
    "B": ("Local LLM", "Qwen3 4B through Ollama. Runs on your computer, so no review text leaves it."),
    "C": ("Claude", "Claude Sonnet 5.5 through the Anthropic API. Most accurate, including on mixed or sarcastic "
                    "reviews. Billed per token."),
    "H": ("Balanced", "The specialized model labels every review. Claude re-checks only the ones it is unsure "
                      "about, for close to Claude's accuracy at lower cost."),
}
ORDER = ("A", "B", "C", "H")


def api_key() -> str | None:
    return SS.api_key or os.getenv("ANTHROPIC_API_KEY") or None


def show(fig, key: str | None = None):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False}, key=key)


def table(df, **kw):
    st.dataframe(df, width="stretch", hide_index=True, **kw)


def pct(x, nd=0):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{nd}f}%"


def money(v: float) -> str:
    return f"${v:.4f}" if v < 0.01 else f"${v:.2f}"


def bench() -> dict:
    """Saved benchmark results on the research dataset (accuracy, speed, cost per model)."""
    return D.cached_results(D.files_signature(), SS.watts, SS.usd_kwh, json.dumps(C.DEFAULT_WEIGHTS))


def mode_stats() -> dict[str, dict]:
    """Measured accuracy, cost per 1,000 reviews and speed for each mode, from the benchmark."""
    try:
        res = bench()
    except Exception:
        return {}
    ov = (res.get("human_eval") or {}).get("overall", {})
    costs, tt = res.get("costs", {}), pd.DataFrame(res.get("timing", []))
    out = {}
    for k in ("A", "B", "C"):
        s = {}
        if k in ov:
            s["accuracy"] = ov[k]["accuracy"]
        if k in costs:
            s["usd_per_1k"] = 1000 * (costs[k]["api_usd_per_review"] + costs[k]["electricity_usd_per_review_assumed"])
        if len(tt) and (tt["pipeline"] == k).any():
            g = tt[tt["pipeline"] == k].sort_values("sample_size").iloc[-1]
            s["per_s"] = g["median_throughput"]
        out[k] = s
    bal = (res.get("hybrid") or {}).get("balanced_example")
    if bal:
        out["H"] = {"accuracy": bal["accuracy"], "usd_per_1k": bal["usd_per_1k"], "per_s": bal.get("reviews_per_s"),
                    "share": bal["share_escalated"], "threshold": bal["threshold"]}
    return out


def balanced_threshold() -> float:
    return (mode_stats().get("H") or {}).get("threshold", DEFAULT_THRESHOLD)


def hybrid_panel(res: dict, key: str) -> None:
    """Interactive cut-off: what happens as more reviews go to Claude (simulated from saved predictions)."""
    hy = res.get("hybrid") or {}
    cur = (hy.get("curves") or {}).get("C")
    if not cur:
        return
    bal, full = hy["balanced_example"], cur[-1]
    section("How the Balanced mode trades cost for accuracy",
            "The specialized model scores how sure it is about each review. Reviews below a cut-off go to Claude. "
            "Move the slider to see accuracy and cost at each setting.")
    labels = [f"{r['share_escalated']:.0%}" for r in cur]
    pick_lab = st.select_slider("Share of reviews sent to Claude", options=labels,
                                value=labels[cur.index(next(r for r in cur if r["threshold"] == bal["threshold"]))],
                                key=f"hybrid_{key}")
    r = cur[labels.index(pick_lab)]
    a, b = st.columns([1, 1.25])
    with a:
        kpi_row([("Sent to Claude", f"{r['share_escalated']:.0%}", "least confident reviews", C.PIPELINE_COLORS["C"]),
                 ("Accuracy", f"{r['accuracy']:.0%}", f"{r['correct']} of {r['n']} labeled", "#34D399"),
                 ("Per 1,000 reviews", money(r["usd_per_1k"]), f"Claude alone {money(full['usd_per_1k'])}", "#FBBF24")])
        st.markdown('<div class="pl-note">' + ("<b>Default Balanced setting.</b> " if r["threshold"] == bal["threshold"]
                                                else "") + (
            "Specialized model only: cheapest and fastest, least accurate." if r["share_escalated"] == 0 else
            "Claude on everything: most accurate, highest cost." if r["share_escalated"] == 1 else
            f"Reviews the specialized model is less than {r['threshold']:.0%} sure about go to Claude.") + "</div>",
            unsafe_allow_html=True)
    with b:
        show(ch.hybrid_curve(cur, r), key=f"hybrid_chart_{key}")
    st.caption("Measured on the 30 hand-labeled reviews from saved predictions, with no extra model calls. The "
               "cut-off was chosen on the same 30 reviews, so confirm it on more labels before relying on it.")


def issue_stats(row, with_score: bool = True) -> str:
    return (f'{int(row["n_reviews"])} reviews ({row["share"]:.0%} of the app) · {pct(row["negativity"])} negative'
            + (f' · score {row["score"]:.0f}/100' if with_score else ""))


def quotes_for(theme: dict, by_id: pd.DataFrame, n: int = 3) -> list[str]:
    ev = list(dict.fromkeys(theme.get("representative_feedback_ids", []) + theme["associated_feedback_ids"]))
    return [str(by_id.loc[f, "cleaned_feedback_text"]) for f in ev if f in by_id.index][:n]


def jira_preview(summary: str, prio: str, desc: str, labels: list[str]) -> None:
    """What the ticket would look like in Jira, and the exact API request. Shown when Jira is not connected."""
    body = ""
    for block in jira.to_adf(desc)["content"]:
        if block["type"] == "paragraph":
            txt = block["content"][0]["text"]
            is_h = txt in ("Evidence", "What customers said", "Suggested next steps")
            body += f'<div class="{"h" if is_h else "p"}">{esc(txt)}</div>'
        else:
            body += "<ul>" + "".join(f'<li>{esc(li["content"][0]["content"][0]["text"])}</li>'
                                     for li in block["content"]) + "</ul>"
    pc = {"Highest": "#F87171", "High": "#FB923C", "Medium": "#FBBF24", "Low": "#60A5FA", "Lowest": "#94A3B8"}[prio]
    st.markdown(
        '<div class="pl-jira"><div class="bar"><span class="note">Preview: Jira is not connected, so nothing was sent'
        '</span></div><div class="grid"><div class="main"><div class="crumb">Project / New issue</div>'
        f'<div class="title">{esc(summary)}</div><div class="lbl">Description</div>{body}</div>'
        '<div class="side"><div class="f"><span>Status</span><b class="status">To Do</b></div>'
        '<div class="f"><span>Type</span><b>Task</b></div>'
        f'<div class="f"><span>Priority</span><b><i style="background:{pc}"></i>{esc(prio)}</b></div>'
        '<div class="f"><span>Labels</span><b>' + " ".join(f'<em>{esc(x)}</em>' for x in labels) + '</b></div>'
        '<div class="f"><span>Reporter</span><b>ProductLens</b></div></div></div></div>', unsafe_allow_html=True)
    with st.expander("API request ProductLens sends to Jira"):
        st.code("POST https://<your-site>.atlassian.net/rest/api/3/issue\nAuthorization: Basic <email:api-token>\n\n"
                + json.dumps({"fields": jira.build_fields({"summary": summary, "description": desc, "priority": prio,
                                                           "labels": labels})}, indent=2), language="http")
    st.caption("To create real tickets, add JIRA_URL, JIRA_EMAIL, JIRA_API_TOKEN and JIRA_PROJECT_KEY to .env and "
               "restart the app. The Preview button then becomes Send to Jira.")


def ticket_editor(tid: str) -> None:
    """Editable draft of a Jira ticket. Nothing is sent until the user clicks Send."""
    d = SS.draft
    st.markdown('<div class="pl-ticket-h">Draft Jira ticket</div>', unsafe_allow_html=True)
    s1, s2 = st.columns([3, 1])
    summary = s1.text_input("Summary", d["summary"], key=f"tk_sum_{tid}")
    levels = ["Highest", "High", "Medium", "Low", "Lowest"]
    prio = s2.selectbox("Priority", levels, index=levels.index(d["priority"]), key=f"tk_pri_{tid}")
    desc = st.text_area("Description", d["description"], height=330, key=f"tk_desc_{tid}")
    cfg = jira.config_from_env()
    full = f"{summary}\nPriority: {prio}\n\n{desc}"
    b1, b2, b3 = st.columns([1.3, 1, .6])
    if cfg.ready:
        send = b1.button(f"Send to Jira ({cfg.project})", type="primary", key=f"tk_send_{tid}", width="stretch")
    else:
        send = False
        if b1.button("Preview in Jira", type="primary", key=f"tk_prev_{tid}", width="stretch"):
            SS[f"prev_{tid}"] = not SS.get(f"prev_{tid}", False)
    b2.download_button("Download as text", full.encode("utf-8"), file_name="ticket.txt", key=f"tk_dl_{tid}",
                       width="stretch")
    if b3.button("Close", key=f"tk_close_{tid}", width="stretch"):
        SS.draft = None
        st.rerun()
    if not cfg.ready and SS.get(f"prev_{tid}"):
        jira_preview(summary, prio, desc, d.get("labels", []))
    with st.expander("Copy as plain text"):
        st.code(full, language=None)
    if send:
        try:
            SS.created[tid] = jira.create_issue({"summary": summary, "description": desc, "priority": prio,
                                                 "labels": d.get("labels", [])}, cfg)
        except Exception as exc:
            st.error(str(exc))
    if tid in SS.created:
        c = SS.created[tid]
        st.success(f"Created {c['key']} in Jira.")
        st.link_button(f"Open {c['key']}", c["url"])


# ------------------------------------------------------------------ sidebar
if "pending_dataset" in SS:  # set by an import, applied before the selectbox exists
    SS.dataset = SS.pop("pending_dataset")

with st.sidebar:
    st.markdown('<div class="pl-side-brand">' + logo_img(30) + '<div><div class="t">ProductLens</div>'
                '<div class="s">Customer reviews to product priorities</div></div></div>', unsafe_allow_html=True)
    opts = D.list_datasets()
    if SS.get("dataset") not in opts:
        SS.dataset = opts[0]
    choice = st.selectbox("Dataset", opts, key="dataset", help="Switch between the sample data and your imports.")
    kind = D.dataset_kind(choice)
    st.markdown(badge({"real": "Sample: real public reviews", "uploaded": "Your imported data",
                       "synthetic": "Made-up demo data"}[kind], {"real": "real", "uploaded": "up",
                                                                 "synthetic": "syn"}[kind]), unsafe_allow_html=True)
    df_all = D.load_frame(choice)
    results = D.load_results(choice) if len(df_all) else {}
    if kind == "real" and {"A", "C"} <= set(results):
        results["H"] = combine(results["A"], results["C"], balanced_threshold())
    avail = [k for k in ORDER if k in results]
    apps = sorted(df_all["product_name"].unique()) if len(df_all) else []
    sources = sorted(df_all["source"].unique()) if len(df_all) else []
    f_apps, f_src, f_sent = apps, sources, list(C.SENTIMENT_LABELS)

    st.markdown('<div class="pl-side-h">Connections</div>', unsafe_allow_html=True)
    from src.models.local_llm import OllamaLLM

    ok_ol = st.cache_data(ttl=30, show_spinner=False)(lambda: OllamaLLM().available()[0])()
    jcfg = jira.config_from_env()
    for name, ok, note in [("Claude API key", bool(api_key()), "set" if api_key() else "not set"),
                           ("Local LLM (Ollama)", ok_ol, "running" if ok_ol else "not running"),
                           ("Jira", jcfg.ready, jcfg.project if jcfg.ready else "not set up"),
                           ("Apify token", bool(os.getenv("APIFY_TOKEN")),
                            "set" if os.getenv("APIFY_TOKEN") else "optional")]:
        st.markdown(f'<div class="pl-conn"><span class="dot {"on" if ok else "off"}"></span>{esc(name)}'
                    f'<span class="v">{esc(note)}</span></div>', unsafe_allow_html=True)
    st.write("")
    st.caption("Public reviews over-represent vocal customers. Treat scores as a signal for what to look into, "
               "not a measure of business impact.")

# ------------------------------------------------------------------ header
st.markdown('<div class="pl-hero"><div class="title">' + logo_img(40) + 'ProductLens</div><div class="tag">Import '
            'customer reviews, analyze them with the model that fits your budget, and get a ranked list of what to '
            'fix, ready to send to Jira.</div></div>', unsafe_allow_html=True)
if SS.get("flash"):
    st.success(SS.pop("flash"))

T_IMPORT, T_ANALYZE, T_PRIO, T_REVIEWS, T_COMPARE = st.tabs(
    ["1. Import reviews", "2. Analyze", "3. Priorities", "All reviews", "Compare models"])


# ================================================================== 1. IMPORT
def import_form(raw: pd.DataFrame, default_name: str, source: str, key: str) -> None:
    """Map columns from any table of reviews and save it as a dataset."""
    from src.data_processing import detect_columns, from_uploaded_csv

    st.caption(f"{len(raw):,} rows. Columns: {', '.join(map(str, raw.columns[:25]))}"
               + (" ..." if len(raw.columns) > 25 else ""))
    with st.expander("Preview the first 20 rows"):
        table(raw.head(20))
    guess = detect_columns(raw)
    cols = [None] + list(raw.columns)
    st.markdown('<div class="pl-label">Which column holds what? We guessed; correct anything that is wrong.</div>',
                unsafe_allow_html=True)
    mc = st.columns(5)
    m = {}
    for i, (field, lab) in enumerate([("text", "Review text (required)"), ("rating", "Star rating"),
                                      ("date", "Date"), ("title", "Title"), ("id", "Review ID")]):
        m[field] = mc[i].selectbox(lab, cols, index=cols.index(guess[field]) if guess[field] in cols else 0,
                                   key=f"{key}_map_{field}")
    n1, n2 = st.columns(2)
    pname = n1.text_input("Product name", value=default_name, key=f"{key}_name")
    pcat = n2.text_input("Product category", value="Unspecified", key=f"{key}_cat")
    if st.button("Import reviews", type="primary", disabled=not m["text"], key=f"{key}_go"):
        norm = from_uploaded_csv(raw, m, pname, pcat, source=source)
        new = D.save_upload(norm, pname)
        SS.pending_dataset = new
        SS.flash = f"Imported {len(norm):,} reviews as \"{new.split(': ', 1)[1]}\". Next step: 2. Analyze."
        st.rerun()


with T_IMPORT:
    lead("Bring in customer feedback from any source. ProductLens needs one column of review text. Star ratings and "
         "dates are optional but improve the ranking.")
    done = [MODES[k][0] for k in avail]
    card("Current dataset", f'<b>{esc(choice)}</b><div class="pl-note">{len(df_all):,} reviews · {len(apps)} '
                            f'app{"s" if len(apps) != 1 else ""} · analyzed with: '
                            f'{esc(", ".join(done)) if done else "not analyzed yet"}</div>')
    src = st.radio("Where are the reviews coming from?", ["CSV file", "Apify dataset", "Google Play app",
                                                          "Sample dataset"], horizontal=True, key="imp_src")
    if src == "CSV file":
        up = st.file_uploader("CSV file with one review per row", type=["csv"])
        if up is not None:
            from src.sources.csv_source import read_uploaded

            import_form(read_uploaded(up.getvalue()), Path(up.name).stem, "uploaded_csv", "csv")
    elif src == "Apify dataset":
        st.markdown('<div class="pl-note">Run any Apify scraper (Instagram comments, App Store reviews, Trustpilot, '
                    'Google Maps reviews and others), then paste the dataset link here. Each item becomes one review.'
                    '</div>', unsafe_allow_html=True)
        a1, a2, a3 = st.columns([2.2, 1.4, .8])
        ds = a1.text_input("Dataset link or ID", placeholder="https://console.apify.com/storage/datasets/...")
        tok = a2.text_input("Apify API token", type="password", placeholder="optional for public datasets",
                            help="Leave blank to use APIFY_TOKEN from .env. Used for this request only.")
        lim = a3.number_input("Max items", 50, 20000, 2000, 50)
        if st.button("Load dataset", type="primary", disabled=not ds):
            from src.sources.apify_source import fetch_items, items_to_frame, parse_dataset_id

            ph = st.empty()
            try:
                ph.markdown(working("Downloading items from Apify"), unsafe_allow_html=True)
                SS.apify_raw = items_to_frame(fetch_items(parse_dataset_id(ds), tok or os.getenv("APIFY_TOKEN"),
                                                          int(lim)))
                ph.empty()
            except Exception as exc:
                ph.empty()
                st.error(str(exc))
        raw = SS.get("apify_raw")
        if raw is not None:
            if raw.empty:
                st.warning("The dataset has no items.")
            else:
                import_form(raw, "Apify import", "apify", "apify")
    elif src == "Google Play app":
        g1, g2 = st.columns([2.2, 1])
        link = g1.text_input("Google Play link or package name",
                             placeholder="https://play.google.com/store/apps/details?id=com.example.app")
        n_fetch = g2.select_slider("Newest reviews to fetch", [100, 200, 300, 500, 1000], 300)
        if st.button("Fetch reviews", type="primary", disabled=not link):
            from src.data_processing import normalize_records
            from src.sources.app_reviews import fetch_google_play, parse_google_play_id

            try:
                pkg = parse_google_play_id(link)
                try:
                    from google_play_scraper import app as gp_app

                    title = gp_app(pkg, lang="en", country="us")["title"]
                except Exception:
                    title = pkg
                ph = st.empty()
                ph.markdown(working(f"Fetching the newest {n_fetch} reviews for {title}"), unsafe_allow_html=True)
                spec = C.AppSpec(D.slug(title), title, "Unspecified", pkg, "", n_fetch)
                norm = normalize_records(fetch_google_play(spec, pool_size=n_fetch, log=lambda s: None))
                ph.empty()
                if not len(norm):
                    st.error("Google Play returned no reviews for that app.")
                else:
                    new = D.save_upload(norm, title)
                    SS.pending_dataset = new
                    SS.flash = f"Imported {len(norm):,} reviews for {title}. Next step: 2. Analyze."
                    st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    else:
        st.markdown('<div class="pl-note">900 real Google Play reviews (Cal AI, Snapchat and ESPN Fantasy, 300 each), '
                    'already analyzed with every mode. Use it to explore the app without importing anything.</div>',
                    unsafe_allow_html=True)
        if st.button("Use the sample dataset", type="primary", disabled=kind == "real"):
            SS.pending_dataset = D.RESEARCH
            st.rerun()


# ================================================================== 2. ANALYZE
with T_ANALYZE:
    lead("Pick how to analyze the reviews. Every mode finds the sentiment of each review and groups reviews into "
         "recurring issues. Accuracy, cost and speed below were measured on the 900-review sample.")
    stats = mode_stats()
    mcols = st.columns(4)
    for col, k in zip(mcols, ORDER):
        name, desc = MODES[k]
        s = stats.get(k, {})
        facts = []
        if "accuracy" in s:
            facts.append(f"<b>{s['accuracy']:.0%}</b> accurate")
        if "usd_per_1k" in s:
            facts.append(f"<b>{money(s['usd_per_1k'])}</b> per 1,000 reviews")
        if s.get("per_s"):
            facts.append(f"<b>{s['per_s']:.1f}</b> reviews per second")
        need = {"A": (True, "Ready"), "B": (ok_ol, "Ready" if ok_ol else "Start Ollama to use"),
                "C": (bool(api_key()), "Ready" if api_key() else "Needs a Claude API key"),
                "H": (bool(api_key()), "Ready" if api_key() else "Needs a Claude API key")}[k]
        col.markdown(f'<div class="pl-mode" style="--c:{C.PIPELINE_COLORS[k]}"><div class="n">{esc(name)}</div>'
                     f'<div class="d">{esc(desc)}</div><div class="f">{"<br>".join(facts)}</div>'
                     f'<div class="st {"ok" if need[0] else "no"}">{esc(need[1])}'
                     + (" · results saved" if k in results else "") + '</div></div>', unsafe_allow_html=True)
    st.write("")
    an_mode = st.radio("Mode", ORDER, format_func=lambda k: MODES[k][0], horizontal=True, key="an_mode")
    uses_claude = an_mode in ("C", "H")
    if uses_claude:
        with st.container(border=True):
            k1, k2 = st.columns([2, 1])
            key_in = k1.text_input("Claude API key", type="password", value="",
                                   placeholder="uses ANTHROPIC_API_KEY from .env if left blank",
                                   help="Kept in memory for this session only. Never saved or logged.")
            if key_in:
                SS.api_key = key_in
            SS.spend_limit = k2.number_input("Spend limit (USD)", value=float(SS.spend_limit), step=0.5,
                                             min_value=0.0, help="The app stops calling Claude at this amount.")
            per = (stats.get("C") or {}).get("usd_per_1k")
            if per and len(df_all):
                share = (stats.get("H") or {}).get("share", 1) if an_mode == "H" else 1
                st.markdown(f'<div class="pl-note">Estimated cost for {len(df_all):,} reviews: about '
                            f'<b>{money(per * share * len(df_all) / 1000)}</b>'
                            + (f" (about {share:.0%} of reviews go to Claude)" if an_mode == "H" else "")
                            + ". Review text is sent to Anthropic's API; reviewer names are never sent.</div>",
                            unsafe_allow_html=True)
            SS.hosted_authorized = st.checkbox("I agree to send this review text to Anthropic for this session",
                                               value=SS.hosted_authorized)
            with st.expander("Advanced Claude settings"):
                SS.claude_model = st.text_input("Model ID", value=SS.claude_model)
                pr = C.CLAUDE_PRICING.get(SS.claude_model, {"input": 0.0, "output": 0.0})
                pc = st.columns(2)
                pin = pc[0].number_input("Input price (USD per 1M tokens)", value=float(pr["input"]), step=0.1)
                pout = pc[1].number_input("Output price (USD per 1M tokens)", value=float(pr["output"]), step=0.5)
                C.CLAUDE_PRICING[SS.claude_model] = {**pr, "input": pin, "output": pout}
                st.caption(f"Prices checked {C.PRICING_DATE}.")
    if kind == "real":
        st.info("The sample dataset is already analyzed with every mode. Open 3. Priorities to see the results, or "
                "import your own reviews in 1. Import reviews to run a new analysis.")
    elif not len(df_all):
        st.info("Import reviews first.")
    else:
        blocked = (an_mode == "B" and not ok_ol) or (uses_claude and not (api_key() and SS.hosted_authorized))
        if an_mode == "B" and not ok_ol:
            st.caption("The local LLM needs Ollama running with the qwen3:4b model.")
        if st.button(f"Analyze {len(df_all):,} reviews with {MODES[an_mode][0]}", type="primary", disabled=blocked):
            ph = st.empty()
            ph.markdown(working(f"{MODES[an_mode][0]} is analyzing {len(df_all):,} reviews"), unsafe_allow_html=True)
            try:
                from src.models.hosted_llm import ClaudeLLM, SpendGuard

                guard = SpendGuard(limit_usd=SS.spend_limit)
                if an_mode == "H":
                    llm = ClaudeLLM(model=SS.claude_model, api_key=api_key(), guard=guard,
                                    authorized=SS.hosted_authorized)
                    info = D.analyze_balanced(choice, df_all, llm, balanced_threshold(), log=lambda s: None)
                else:
                    info = D.analyze(choice, df_all, an_mode, log=lambda s: None, api_key=api_key(),
                                     authorized=SS.hosted_authorized, guard=guard, model=SS.claude_model)
                ph.empty()
                cost = info["usage"].get("cost_usd", 0) or 0
                SS.flash = (f"{MODES[an_mode][0]} finished in {sum(info['timings'].values()):.0f} s"
                            + (f" (Claude cost about {money(cost)})" if cost else "") + ". Next step: 3. Priorities.")
                st.rerun()
            except Exception as exc:
                ph.error(f"{MODES[an_mode][0]} failed: {exc}")


# ================================================================== 3. PRIORITIES
with T_PRIO:
    from src.opportunities import compute_components, score, sensitivity

    if not avail:
        st.info("No analysis yet. Run one in 2. Analyze.")
    else:
        app_ids = sorted(df_all["product_id"].unique())
        app_names = dict(zip(df_all["product_id"], df_all["product_name"]))
        p1, p2, p3 = st.columns([1.2, 1.2, .8])
        opp_app = p1.selectbox("App", app_ids, format_func=lambda a: app_names[a], key="opp_app")
        default = "C" if "C" in avail else avail[0]
        opp_pipe = p2.selectbox("Results from", avail, index=avail.index(default), key="opp_pipe",
                                format_func=lambda k: MODES[k][0])
        with p3.popover("Scoring weights", width="stretch"):
            st.caption("How much each factor counts toward the 0 to 100 priority score.")
            wf = st.slider("How common", 0.0, 1.0, SS.weights["frequency"], .05)
            wn = st.slider("How negative", 0.0, 1.0, SS.weights["negativity"], .05)
            wr = st.slider("How recent", 0.0, 1.0, SS.weights["recency"], .05)
            if wf + wn + wr == 0:
                st.error("At least one weight must be above zero.")
                wf = 0.5
            SS.weights = {"frequency": wf, "negativity": wn, "recency": wr}
            if st.button("Reset to 50 / 35 / 15"):
                SS.weights = dict(C.DEFAULT_WEIGHTS)
                st.rerun()
        r = results[opp_pipe]
        app_df = df_all[df_all["product_id"] == opp_app]
        themes = [t for t in r["themes"] if t.get("product_id", opp_app) == opp_app and
                  set(t["associated_feedback_ids"]) & set(app_df["feedback_id"])]
        comp = compute_components(app_df, r["assignments"], r["predictions"], themes)
        if comp.empty:
            st.warning("No recurring issues found for this app with these results. There may be too few reviews, "
                       "or the reviews were too different to group.")
        else:
            ranked = score(comp, SS.weights)
            w = ranked.attrs["weights_used"]
            tmeta = {t["theme_id"]: t for t in themes}
            by_id = app_df.set_index("feedback_id")
            st.markdown(f'<div class="pl-note" style="margin:4px 0 14px">{len(ranked)} issues ranked for '
                        f'{esc(app_names[opp_app])} from {len(app_df):,} reviews. The score (0 to 100) combines how '
                        f'common the issue is ({w["frequency"]:.0%}), how negative ({w["negativity"]:.0%}) and how '
                        f'recent ({w["recency"]:.0%}). {pct(comp.attrs["unassigned_share"])} of reviews did not fit '
                        'any issue and are not ranked.</div>', unsafe_allow_html=True)

            def draft_for(row, t):
                return jira.draft_ticket({**row.to_dict(), "keywords": t.get("keywords", [])}, quotes_for(t, by_id),
                                         app_names[opp_app], MODES[opp_pipe][0], len(app_df))

            def draft_button(row, t, tid, label="Draft Jira ticket"):
                if st.button(label, key=f"draft_{tid}", type="primary"):
                    SS.draft = {**draft_for(row, t), "tid": tid}
                    st.rerun()

            # ---- #1 priority
            top = ranked.iloc[0]
            t0 = tmeta[top["theme_id"]]
            tid0 = f"{opp_pipe}-{top['theme_id']}"
            st.markdown(f'<div class="pl-top"><div class="k">Top priority for {esc(app_names[opp_app])}</div>'
                        f'<div class="row"><div class="n">{esc(top["theme_name"])}</div>'
                        f'<div class="s">{top["score"]:.0f}<span>/100</span></div></div>'
                        f'<div class="m">{esc(issue_stats(top, False))}</div>'
                        + "".join(f'<div class="pl-quote">"{esc(q[:300])}"</div>' for q in quotes_for(t0, by_id, 2))
                        + '</div>', unsafe_allow_html=True)
            if SS.draft and SS.draft.get("tid") == tid0:
                with st.container(border=True):
                    ticket_editor(tid0)
            else:
                draft_button(top, t0, tid0)

            # ---- the rest
            section("Other issues, highest priority first")
            for _, row in ranked.iloc[1:10].iterrows():
                t = tmeta[row["theme_id"]]
                tid = f"{opp_pipe}-{row['theme_id']}"
                open_ = bool(SS.draft and SS.draft.get("tid") == tid)
                with st.expander(f"#{int(row['rank'])}   {row['theme_name']}   ·   score {row['score']:.0f}",
                                 expanded=open_):
                    st.markdown(f'<div class="pl-note">{esc(issue_stats(row))}</div>', unsafe_allow_html=True)
                    for q in quotes_for(t, by_id, 3):
                        st.markdown(f'<div class="pl-quote">"{esc(q[:400])}"</div>', unsafe_allow_html=True)
                    if t.get("keywords"):
                        st.caption("Common words: " + ", ".join(t["keywords"][:8]))
                    if open_:
                        ticket_editor(tid)
                    else:
                        draft_button(row, t, tid, "Draft ticket")
            if len(ranked) > 10:
                st.caption(f"{len(ranked) - 10} smaller issues not shown")

            with st.expander("Is this ranking reliable? (weight sensitivity and model agreement)"):
                show(ch.score_components(ranked.head(10), w, f"What drives each score · {app_names[opp_app]}"))
                section("Does the ranking change with different weights?", "Every issue re-ranked under five weightings. Flat lines mean the rank holds no matter how you weigh the factors. This checks the scoring, not business impact.")
                sens, ssum = sensitivity(comp)
                scen = list(C.SENSITIVITY_SCENARIOS)
                s1, s2 = st.columns([1.3, 1])
                with s1:
                    show(ch.rank_bump(sens, scen, "Rank of each issue under five weightings"))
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
                section("Do the models agree?", "The top five issues for this app according to each model.")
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


# ================================================================== ALL REVIEWS
with T_REVIEWS:
    from src import labeling

    lead("Every review with the sentiment and issue each model assigned. Use it to spot-check the models or export "
         "the data.")
    label_mode = st.toggle("Label reviews by hand for accuracy testing (hides model results and star ratings)")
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
                st.success("All 30 labels saved. Accuracy in Compare models now uses them; regenerate "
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
        st.caption(f"{len(v):,} reviews shown. When models agree on a review, that does not prove they are right; "
                   "accuracy is only measured on hand-labeled reviews.")
        nice = {"cleaned_feedback_text": "Review", "product_name": "App", "source": "Source", "review_date": "Date",
                "star_rating": "Stars", "human_label": "Hand label"}
        for k in ORDER:
            nice.update({f"sentiment_{k}": f"Sentiment: {MODES[k][0]}", f"theme_{k}": f"Issue: {MODES[k][0]}"})
        nice["conf_A"] = "Specialized model confidence"
        view = v[show_cols].assign(review_date=v["review_date"].astype(str).str[:10]).rename(columns=nice)
        table(view, height=520,
              column_config={"Review": st.column_config.TextColumn(width="large"),
                             "Specialized model confidence": st.column_config.ProgressColumn(
                                 min_value=0, max_value=1, format="%.2f",
                                 help="How sure the specialized model was. Not a calibrated probability.")})
        st.download_button("Export filtered rows (CSV)", v[show_cols].to_csv(index=False).encode("utf-8"),
                           "productlens_feedback.csv", "text/csv")


# ================================================================== COMPARE MODELS
with T_COMPARE:
    if kind != "real":
        st.info("Model comparison uses the 900-review sample, where every model was checked against 30 hand-labeled "
                "reviews. Switch to the sample dataset in the sidebar to see it.")
    else:
        lead("Which model should you use? All four modes analyzed the same 900 reviews. Accuracy is checked against "
             "30 reviews labeled by hand; speed and cost come from repeated runs.")
        res = D.cached_results(D.files_signature(), SS.watts, SS.usd_kwh, json.dumps(C.DEFAULT_WEIGHTS))
        he = res.get("human_eval", {}) or {}
        ov = he.get("overall", {})
        hum = res.get("human", {})
        tt = pd.DataFrame(res.get("timing", []))
        n_lab = hum.get("n_labeled", 0)
        costs = res.get("costs", {})
        best = max(ov, key=lambda k: ov[k]["accuracy"]) if ov else None
        big_tt = tt[tt["sample_size"] == tt["sample_size"].max()] if len(tt) else tt
        fastest = big_tt.sort_values("median_throughput").iloc[-1] if len(big_tt) else None
        per1k = {k: 1000 * (v["api_usd_per_review"] + v["electricity_usd_per_review_assumed"]) for k, v in costs.items()}
        cheapest = min(per1k, key=per1k.get) if per1k else None
        v1, v2, v3 = st.columns(3)
        v1.markdown(verdict("Most accurate", C.PIPELINE_SHORT[best] if best else "Pending",
                            f"{ov[best]['accuracy']:.0%}" if best else "—",
                            (f"Matched the human label on {ov[best]['correct']} of {ov[best]['n']} reviews "
                             f"(plausible range {ov[best]['ci_low']:.0%} to {ov[best]['ci_high']:.0%}).")
                            if best else (f"Needs human labels ({n_lab}/30)." if n_lab < 30 else
                                          "Labels done; waiting for the full 900-review runs to finish."),
                            C.PIPELINE_COLORS.get(best, "#94A3B8")),
                    unsafe_allow_html=True)
        v2.markdown(verdict("Fastest", C.PIPELINE_SHORT[fastest["pipeline"]] if fastest is not None else "Pending",
                            f"{fastest['median_throughput']:.1f} reviews/s" if fastest is not None else "—",
                            (f"Finished {int(fastest['sample_size'])} reviews in {fastest['median_s']:.1f} s "
                             "(median of repeated runs, model already loaded).") if fastest is not None else
                            "Needs benchmark runs.", C.PIPELINE_COLORS.get(fastest["pipeline"] if fastest is not None
                                                                           else "", "#94A3B8")),
                    unsafe_allow_html=True)
        v3.markdown(verdict("Cheapest to run", C.PIPELINE_SHORT[cheapest] if cheapest else "Pending",
                            f"${per1k[cheapest]:.4f} / 1k" if cheapest else "—",
                            ("Electricity estimate (assumed power draw); no per-review API bill." if cheapest in ("A", "B")
                             else "Measured API tokens at list price.") if cheapest else "Needs benchmark runs.",
                            C.PIPELINE_COLORS.get(cheapest, "#94A3B8")), unsafe_allow_html=True)
        if best and fastest is not None and "C" in per1k:
            st.markdown(f'<div class="pl-card" style="margin-top:14px"><b>The trade-off in one sentence.</b> '
                        f'The most accurate approach ({C.PIPELINE_SHORT[best]}) and the fastest '
                        f'({C.PIPELINE_SHORT[fastest["pipeline"]]}) '
                        + ("are the same, which makes the choice easy here."
                           if best == fastest["pipeline"] else
                           "are different, so the real question is whether the accuracy gap is worth the extra time "
                           "and cost for your use case.")
                        + f' Claude cost ${per1k["C"]:.2f} per 1,000 reviews.</div>', unsafe_allow_html=True)
        hybrid_panel(res, "lab")
        st.write("")
        if n_lab < 30:
            st.markdown(badge(f"ACCURACY PENDING: {n_lab} of 30 human labels", "pending") +
                        " Accuracy, confidence intervals and significance tests appear once labels exist. Use "
                        "All reviews → Label reviews by hand.", unsafe_allow_html=True)
        if res.get("uncompleted"):
            st.warning(f"{len(res['uncompleted'])} planned trials were not completed: "
                       + "; ".join(f"{u['pipeline']} n={u['sample_size']} t={u['trial']} ({u['reason']})"
                                   for u in res["uncompleted"][:6]))

        section("Side by side", "The three base models on the same reviews. Accuracy uses the 30 hand-labeled reviews; speed and cost use the full benchmark runs.")
        rows = []
        for k in ("A", "B", "C"):
            row = {"Model": C.PIPELINES[k]}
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
            pc = pd.DataFrame([{"Model": k, "Class": c, **{m: round(v[m], 3) for m in ("precision", "recall", "f1")},
                                "Support": v["support"]} for k in sorted(ov) for c, v in ov[k]["per_class"].items()])
            with st.expander("Per-class precision / recall / F1"):
                table(pc)

            section("Is the accuracy gap real or chance?", "Exact McNemar test on the same 30 reviews (Holm-corrected, "
                "α = 0.05). With 30 reviews, only large gaps can be told apart from chance.")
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
                       "a non-significant result does not show the models are equivalent.")

        section("Speed and scaling", "Repeated runs at 100, 300 and 900 reviews with the models already loaded.")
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
            st.info("No full benchmark runs yet. Run "
                    "`python scripts/run_benchmark.py --mode full`.")

        section("Cost and hardware", "API cost is measured from billed tokens; local cost is an electricity "
                "estimate from an assumed power draw.")
        with st.expander("Change electricity assumptions"):
            SS.watts = st.number_input("Average power draw under load (W)", 10.0, 1000.0, float(SS.watts), 10.0)
            SS.usd_kwh = st.number_input("Electricity price (USD/kWh)", 0.01, 1.0, float(SS.usd_kwh), 0.01)
        c1, c2 = st.columns(2)
        with c1:
            if res.get("costs"):
                crow = []
                for k, v in res["costs"].items():
                    crow.append({"Model": C.PIPELINE_SHORT[k],
                                 "Type": "API (measured tokens × list price)" if k == "C" else
                                 "Electricity (assumed power)",
                                 **{f"$ {n}": v["api_projection" if k == "C" else "electricity_projection_assumed"][n]
                                    for n in ("per_1", "per_100", "per_1,000", "per_10,000", "per_100,000")}})
                table(pd.DataFrame(crow))
                st.caption("Per 10k / 100k are linear extrapolations, not measurements. Local models have no "
                           "per-token charges, but hardware, power and maintenance are not free.")
        with c2:
            rs = pd.DataFrame(res.get("resources", []))
            if len(rs):
                table(rs)
                st.caption("Local LLM memory includes the separate Ollama processes. GPU memory is device-wide. "
                           "Claude's provider-side resources are not observable.")
        rel = pd.DataFrame(res.get("reliability", []))
        if len(rel):
            with st.expander("Reliability & output consistency"):
                table(rel)
                st.json(res.get("consistency", {}))

        section("Issue grouping", "How many issues each model found and how similarly they grouped the same "
                "reviews (similarity, not correctness).")
        tdesc = res.get("theme_descriptives", {})
        if tdesc:
            trow = [{"Model": C.PIPELINE_SHORT[k], "App": a, "Issues": v["n_themes"], "Coverage": pct(v["coverage"]),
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
                st.caption("Adjusted Rand Index measures how similarly two models group the same reviews. "
                           "It is agreement, not correctness: no reference topic annotation exists.")

        section("Hypotheses", "Five predictions written before the experiment, each "
                "classified from the measurements.")
        for h, v in res.get("hypotheses", {}).items():
            stt = v["status"]
            kind_b = ("syn" if stt.startswith("Not supported") else "real" if stt.startswith("Supported") else
                      "proj" if stt.startswith("Inconclusive") else "pending")
            st.markdown(f'{badge(h + " · " + v["status"], kind_b)} <span class="pl-note">{esc(v["basis"])}</span>',
                        unsafe_allow_html=True)

        section("Results by app", "Only about 10 labeled reviews per app, so treat these as descriptive.")
        for app, per in (he.get("by_app") or {}).items():
            with st.expander(C.APP_BY_ID[app].product_name if app in C.APP_BY_ID else app):
                table(pd.DataFrame([{"Model": C.PIPELINE_SHORT[k], "n": m["n"], "Accuracy": pct(m["accuracy"]),
                                     "95% CI": f"{m['ci_low']:.0%} to {m['ci_high']:.0%}"} for k, m in per.items()]))
                dist = {k: v["by_app"].get(C.APP_BY_ID[app].product_name, {})
                        for k, v in res.get("sentiment_distribution", {}).items()}
                st.caption("Predicted sentiment mix on all reviews of this app: " +
                           " | ".join(f"{k}: " + ", ".join(f"{l} {p:.0%}" for l, p in sorted(dd.items()))
                                      for k, dd in dist.items()))

        if len([k for k in results if k in 'ABC']) >= 2:
            section("Where the models disagreed", "Reviews that got a different sentiment from different models.")
            from src.evaluation import disagreements

            dis = disagreements({k: v["predictions"] for k, v in results.items() if k in ("A", "B", "C")}, df_all)
            table(dis.drop(columns=["n_distinct"]).rename(columns={"cleaned_feedback_text": "review"}), height=300)

        section("Run history and downloads")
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
        with st.expander("Re-run the benchmark"):
            b1, b2 = st.columns([1, 1.4])
            with b1:
                mode = st.radio("Configuration", ["quick", "full"], horizontal=True,
                                format_func=lambda m: {"quick": "Quick test (30 labeled reviews, 1 trial)",
                                                       "full": "Full experiment (100/300/900, repeated trials)"}[m])
                bpipes = st.multiselect("Models to run", ["A", "B", "C"], default=["A", "B"],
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
