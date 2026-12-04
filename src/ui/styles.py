"""Dark analytical-terminal theme: blurred infrastructure-style backdrop, liquid-glass tabs,
translucent cards. Animations are only rendered while real work is running.

The background is the project's ML image (web/assets/bg.jpg, darkened and blurred), fixed behind
every layer. Respects prefers-reduced-motion.
"""
from __future__ import annotations

import base64
import html
from pathlib import Path

import streamlit as st

from src.config import PIPELINE_COLORS, PIPELINE_SHORT

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
:root{
  --bg:#05070d; --panel:rgba(17,24,39,.55); --panel-strong:rgba(17,24,39,.78); --border:rgba(148,163,184,.16);
  --border-strong:rgba(148,163,184,.28); --text:#E5E7EB; --muted:#94A3B8; --faint:#64748B;
  --a:#38BDF8; --b:#A78BFA; --c:#F59E0B; --human:#34D399; --neg:#F87171; --pos:#34D399; --neu:#CBD5E1;
  --radius:16px;
}
html, body, [data-testid="stAppViewContainer"]{ background:var(--bg) !important; color:var(--text);
  font-family:'Inter',system-ui,sans-serif; }
[data-testid="stAppViewContainer"]::before{
  content:""; position:fixed; inset:0; z-index:0; pointer-events:none; background-color:var(--bg);
  background-image:linear-gradient(180deg, rgba(5,7,13,.08) 0%, rgba(5,7,13,.22) 55%, rgba(5,7,13,.45) 100%), url(__BG__);
  background-size:cover; background-position:center;
}
[data-testid="stAppViewContainer"]::after{ content:""; position:fixed; inset:0; z-index:0; pointer-events:none;
  background:radial-gradient(120% 90% at 50% 0%, transparent 40%, rgba(2,4,8,.75) 100%); }
[data-testid="stHeader"]{ background:transparent; }
.main .block-container, [data-testid="stMainBlockContainer"]{ position:relative; z-index:1; padding-top:1.6rem;
  max-width:1440px; }
[data-testid="stSidebar"]{ background:rgba(8,12,22,.72) !important; backdrop-filter:blur(18px);
  border-right:1px solid var(--border); }
h1,h2,h3,h4{ font-family:'Inter',sans-serif; letter-spacing:-.01em; color:#F8FAFC; }
p, li, label, .stMarkdown{ color:var(--text); }
code, .mono{ font-family:'JetBrains Mono',monospace; }
small, .muted{ color:var(--muted); }

/* liquid-glass tabs */
.stTabs [data-baseweb="tab-list"], .stTabs [role="tablist"]{ gap:6px; padding:6px; border-radius:999px; width:fit-content;
  background:linear-gradient(180deg, rgba(255,255,255,.07), rgba(255,255,255,.02));
  border:1px solid var(--border-strong); backdrop-filter:blur(20px) saturate(160%);
  box-shadow:inset 0 1px 0 rgba(255,255,255,.08), 0 10px 30px rgba(0,0,0,.35); }
.stTabs [data-baseweb="tab"], .stTabs [data-testid="stTab"]{ height:38px; padding:0 18px; border-radius:999px; color:var(--muted);
  font-weight:500; background:transparent; transition:background .25s ease,color .25s ease; }
.stTabs [data-baseweb="tab"]:hover, .stTabs [data-testid="stTab"]:hover{ color:#F1F5F9; background:rgba(255,255,255,.05); }
.stTabs [aria-selected="true"]{ border-bottom:none !important; color:#F8FAFC !important;
  background:linear-gradient(180deg, rgba(56,189,248,.22), rgba(56,189,248,.08)) !important;
  box-shadow:inset 0 1px 0 rgba(255,255,255,.18); }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"]{ display:none; }
.stTabs [role="tablist"]{ border-bottom:none !important; display:flex; align-items:center; }
.stTabs [data-testid="stTab"]{ display:flex; align-items:center; cursor:pointer; border:none !important; }
.stTabs [data-testid="stTab"] p{ font-weight:500; font-size:.92rem; }
/* quiet multiselect chips */
[data-testid="stMultiSelectTagsContainer"] span[data-tag]{ background:rgba(56,189,248,.12) !important;
  color:#BAE6FD !important; border:1px solid rgba(56,189,248,.28) !important; border-radius:8px !important; }

/* glass surfaces: one consistent recipe (translucent fill, blur, hairline border, top highlight) */
.pl-card{ background:linear-gradient(180deg, rgba(255,255,255,.055), rgba(255,255,255,.02));
  border:1px solid rgba(255,255,255,.08); border-radius:18px; padding:18px 20px; margin-bottom:14px;
  backdrop-filter:blur(22px) saturate(150%); -webkit-backdrop-filter:blur(22px) saturate(150%);
  box-shadow:inset 0 1px 0 rgba(255,255,255,.07), 0 10px 30px rgba(0,0,0,.25); }
.pl-card h4{ margin:0 0 6px 0; font-size:1rem; font-weight:600; }
.pl-kpi{ background:linear-gradient(180deg, rgba(255,255,255,.06), rgba(255,255,255,.02));
  border:1px solid rgba(255,255,255,.08); border-radius:18px; padding:16px 18px; min-height:96px;
  backdrop-filter:blur(22px) saturate(150%); box-shadow:inset 0 1px 0 rgba(255,255,255,.07); }
.pl-kpi .lbl{ font-size:.8rem; color:var(--muted); font-weight:500; }
.pl-kpi .val{ font-size:1.65rem; font-weight:600; color:#F8FAFC; margin-top:2px; font-variant-numeric:tabular-nums;
  letter-spacing:-.01em; }
.pl-kpi .sub{ font-size:.78rem; color:var(--faint); margin-top:2px; }
.pl-kpi .accent{ display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:8px;
  background:var(--glow,#38BDF8); vertical-align:middle; }
.pl-badge{ display:inline-block; padding:2px 10px; border-radius:999px; font-size:.72rem; font-weight:600;
  border:1px solid currentColor; margin-right:6px; letter-spacing:.02em; background:rgba(255,255,255,.03); }
.pl-real{ color:#34D399; } .pl-syn{ color:#F472B6; } .pl-up{ color:#FBBF24; } .pl-proj{ color:#94A3B8; }
.pl-pending{ color:#FBBF24; }
.pl-quote{ border-left:2px solid rgba(56,189,248,.45); padding:8px 14px; margin:8px 0; color:#CBD5E1;
  font-size:.92rem; line-height:1.55; background:rgba(255,255,255,.025); border-radius:0 12px 12px 0; }
.pl-hero{ margin:2px 0 14px; }
.pl-hero .title{ font-size:1.6rem; font-weight:600; color:#F8FAFC; letter-spacing:-.02em; display:flex; align-items:center; gap:12px; }
.pl-hero .title img{ width:36px; height:36px; }
.pl-hero .tag{ color:var(--muted); font-size:.95rem; margin-top:2px; }
.pl-section{ font-size:1.02rem; font-weight:600; color:#F1F5F9; margin:28px 0 4px; padding-top:14px;
  border-top:1px solid rgba(255,255,255,.06); }
.pl-section-sub{ font-size:.85rem; color:var(--muted); margin:0 0 10px; }
.pl-note{ font-size:.82rem; color:var(--muted); line-height:1.5; }
/* intro banner at the top of each tab */
.pl-intro{ display:flex; gap:18px; align-items:flex-start; padding:16px 20px; margin:6px 0 18px;
  border-radius:18px; border:1px solid rgba(56,189,248,.18);
  background:linear-gradient(135deg, rgba(56,189,248,.09), rgba(167,139,250,.05) 60%, rgba(255,255,255,.02));
  backdrop-filter:blur(22px) saturate(150%); }
.pl-intro .q{ font-weight:600; color:#F8FAFC; font-size:1rem; }
.pl-intro .a{ color:#CBD5E1; font-size:.9rem; line-height:1.55; margin-top:3px; }
.pl-intro .how{ color:var(--muted); font-size:.82rem; margin-top:6px; }
/* how-it-works steps */
.pl-steps{ display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin:4px 0 16px; }
.pl-step{ padding:14px 16px; border-radius:16px; border:1px solid rgba(255,255,255,.07);
  background:rgba(255,255,255,.03); backdrop-filter:blur(18px); }
.pl-step .n{ width:24px; height:24px; border-radius:50%; display:inline-flex; align-items:center; justify-content:center;
  font-size:.78rem; font-weight:600; color:#05070d; background:#38BDF8; margin-right:8px; }
.pl-step .t{ font-weight:600; color:#F1F5F9; font-size:.92rem; }
.pl-step .d{ color:var(--muted); font-size:.82rem; margin-top:6px; line-height:1.45; }
/* verdict cards */
.pl-verdict{ padding:18px; border-radius:18px; border:1px solid rgba(255,255,255,.08); height:100%;
  background:linear-gradient(180deg, rgba(255,255,255,.06), rgba(255,255,255,.015)); backdrop-filter:blur(22px); }
.pl-verdict .k{ font-size:.8rem; color:var(--muted); }
.pl-verdict .w{ font-size:1.2rem; font-weight:600; margin-top:4px; }
.pl-verdict .m{ font-size:1.9rem; font-weight:600; color:#F8FAFC; margin-top:6px; font-variant-numeric:tabular-nums; }
.pl-verdict .e{ font-size:.82rem; color:#CBD5E1; margin-top:6px; line-height:1.45; }
@media (max-width: 900px){ .pl-steps{ grid-template-columns:1fr; } }

/* thinking orb + dot matrix (only rendered during real processing) */
.pl-work{ display:flex; align-items:center; gap:16px; padding:14px 18px; border-radius:14px;
  background:var(--panel-strong); border:1px solid var(--border); }
.pl-orb{ width:34px; height:34px; border-radius:50%; position:relative; flex:none;
  background:radial-gradient(circle at 35% 30%, #E0F2FE 0%, #38BDF8 30%, #6366F1 62%, #1E1B4B 100%);
  box-shadow:0 0 22px rgba(56,189,248,.55), inset 0 -4px 10px rgba(0,0,0,.35);
  animation:pl-breathe 2.4s ease-in-out infinite; }
.pl-orb::before{ content:""; position:absolute; inset:-6px; border-radius:50%;
  border:1px solid rgba(56,189,248,.35); animation:pl-ring 2.4s ease-out infinite; }
.pl-dots{ display:grid; grid-template-columns:repeat(8,5px); gap:4px; }
.pl-dots span{ width:5px; height:5px; border-radius:1px; background:#38BDF8; opacity:.15;
  animation:pl-blink 1.6s infinite; }
@keyframes pl-breathe{ 0%,100%{ transform:scale(.94); filter:hue-rotate(0deg);} 50%{ transform:scale(1.04);
  filter:hue-rotate(28deg);} }
@keyframes pl-ring{ 0%{ transform:scale(.9); opacity:.9;} 100%{ transform:scale(1.5); opacity:0;} }
@keyframes pl-blink{ 0%,100%{ opacity:.12;} 40%{ opacity:1;} }
@media (prefers-reduced-motion: reduce){ .pl-orb, .pl-orb::before, .pl-dots span{ animation:none; } }

/* widgets */
.stButton>button, .stDownloadButton>button{ border-radius:12px; border:1px solid var(--border-strong);
  background:linear-gradient(180deg, rgba(255,255,255,.08), rgba(255,255,255,.02)); color:#F1F5F9;
  transition:transform .15s ease, box-shadow .2s ease, border-color .2s ease; }
.stButton>button:hover, .stDownloadButton>button:hover{ border-color:rgba(56,189,248,.6);
  }
.stButton>button[kind="primary"]{ background:linear-gradient(180deg, rgba(56,189,248,.35), rgba(56,189,248,.15));
  border-color:rgba(56,189,248,.55); }
[data-testid="stDataFrame"], [data-testid="stTable"]{ border:1px solid var(--border); border-radius:12px; }
[data-testid="stExpander"]{ background:var(--panel); border:1px solid var(--border) !important; border-radius:14px; }
[data-testid="stMetric"]{ background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:12px 14px; }
div[data-baseweb="select"]>div, .stTextInput input, .stNumberInput input, .stTextArea textarea{
  background:rgba(15,23,42,.7) !important; border-color:var(--border-strong) !important; }

/* ---- website match: logo-blue primary actions, calmer surfaces ---- */
[data-testid="stToolbar"] [data-testid="stAppDeployButton"], .stAppDeployButton{ display:none !important; }
.stButton>button[kind="primary"], .stDownloadButton>button[kind="primary"], .stLinkButton>a{
  background:linear-gradient(135deg,#6a9de0 0%,#2f60bc 38%,#1649b0 62%,#011c6f 100%) !important;
  border:1px solid rgba(186,215,247,.45) !important; color:#fff !important; font-weight:600;
  box-shadow:inset 0 1px 0 rgba(255,255,255,.3); }
.stButton>button[kind="primary"]:hover{ filter:brightness(1.1); }
.stButton>button[kind="primary"]:disabled{ filter:grayscale(.7) brightness(.7); box-shadow:none; }
.stTabs [aria-selected="true"]{ background:linear-gradient(135deg,rgba(106,157,224,.35),rgba(22,73,176,.35)) !important;
  box-shadow:inset 0 1px 0 rgba(255,255,255,.18) !important; }
.pl-lead{ color:#E6E9EF; font-size:1rem; line-height:1.6; max-width:860px; margin:6px 0 18px; }
.pl-label{ font-size:.9rem; font-weight:600; color:#F1F5F9; margin:14px 0 6px; }
.pl-side-brand{ display:flex; gap:10px; align-items:center; margin:0 0 14px; }
.pl-side-brand .t{ font-weight:600; font-size:1.1rem; color:#F8FAFC; }
.pl-side-brand .s{ font-size:.78rem; color:var(--muted); }
.pl-side-h{ font-size:.84rem; font-weight:500; color:var(--muted); margin:24px 0 8px; }
.pl-conn{ display:flex; align-items:center; gap:8px; font-size:.86rem; color:#E2E8F0; padding:5px 0; }
.pl-conn .dot{ width:8px; height:8px; border-radius:50%; flex:none; }
.pl-conn .dot.on{ background:#34D399; }
.pl-conn .dot.off{ background:#475569; }
.pl-conn .v{ margin-left:auto; color:var(--muted); font-size:.8rem; }
.pl-mode{ height:100%; padding:16px 18px; border-radius:18px; border:1px solid rgba(255,255,255,.08);
  border-top:2px solid var(--c); background:rgba(14,18,30,.58); backdrop-filter:blur(22px); }
.pl-mode .n{ font-weight:600; font-size:1.05rem; color:#F8FAFC; }
.pl-mode .d{ color:#CBD5E1; font-size:.84rem; line-height:1.5; margin-top:6px; min-height:84px; }
.pl-mode .f{ color:#E2E8F0; font-size:.84rem; line-height:1.7; margin-top:10px; padding-top:10px;
  border-top:1px solid rgba(255,255,255,.07); }
.pl-mode .f b{ color:#fff; }
.pl-mode .st{ margin-top:10px; font-size:.78rem; font-weight:600; }
.pl-mode .st.ok{ color:#34D399; } .pl-mode .st.no{ color:#FBBF24; }
.pl-top{ position:relative; padding:22px 24px; border-radius:20px; margin:0 0 12px;
  background:linear-gradient(180deg,rgba(22,73,176,.22),rgba(14,18,30,.6)); border:1px solid rgba(106,157,224,.45);
  backdrop-filter:blur(22px); }
.pl-top .k{ font-size:.88rem; font-weight:500; color:#93C5FD; }
.pl-top .row{ display:flex; align-items:flex-end; justify-content:space-between; gap:16px; margin-top:6px; }
.pl-top .n{ font-size:1.6rem; font-weight:600; color:#fff; letter-spacing:-.01em; }
.pl-top .s{ font-size:2.6rem; font-weight:600; color:#fff; line-height:1; font-variant-numeric:tabular-nums; }
.pl-top .s span{ font-size:1rem; color:var(--muted); margin-left:2px; }
.pl-top .m{ color:#CBD5E1; font-size:.9rem; margin:8px 0 6px; }
.pl-ticket-h{ font-weight:600; font-size:1rem; color:#F8FAFC; margin:2px 0 6px; }
/* Jira issue preview */
.pl-jira{ margin:14px 0 10px; border-radius:12px; overflow:hidden; background:#1D2125; border:1px solid #2C333A;
  font-family:-apple-system,'Segoe UI',Inter,sans-serif; }
.pl-jira .bar{ padding:8px 16px; background:#22272B; border-bottom:1px solid #2C333A; }
.pl-jira .note{ font-size:.78rem; color:#FBBF24; }
.pl-jira .grid{ display:grid; grid-template-columns:1fr 240px; }
.pl-jira .main{ padding:18px 22px; color:#B6C2CF; font-size:.88rem; line-height:1.55; }
.pl-jira .crumb{ font-size:.78rem; color:#8C9BAB; }
.pl-jira .title{ font-size:1.35rem; font-weight:500; color:#DEE4EA; margin:6px 0 14px; }
.pl-jira .lbl{ font-size:.8rem; font-weight:600; color:#DEE4EA; margin-bottom:6px; }
.pl-jira .h{ font-weight:600; color:#DEE4EA; margin-top:10px; }
.pl-jira .p{ margin:4px 0; }
.pl-jira ul{ margin:4px 0 4px 18px; padding:0; } .pl-jira li{ margin:2px 0; }
.pl-jira .side{ padding:18px 16px; border-left:1px solid #2C333A; }
.pl-jira .f{ display:flex; flex-direction:column; gap:3px; margin-bottom:14px; font-size:.82rem; }
.pl-jira .f span{ color:#8C9BAB; font-size:.75rem; }
.pl-jira .f b{ font-weight:500; color:#DEE4EA; display:flex; align-items:center; gap:6px; flex-wrap:wrap; }
.pl-jira .f b i{ width:8px; height:8px; border-radius:2px; display:inline-block; }
.pl-jira .status{ width:fit-content; padding:1px 8px; border-radius:4px; background:#2C333A; font-size:.75rem; }
.pl-jira em{ font-style:normal; font-size:.75rem; padding:1px 6px; border-radius:4px; background:#2C333A; }
@media (max-width:900px){ .pl-jira .grid{ grid-template-columns:1fr; } .pl-jira .side{ border-left:0; border-top:1px solid #2C333A; } }
</style>
"""


ASSETS = Path(__file__).resolve().parents[2] / "web" / "assets"


def _data_uri(name: str, mime: str) -> str:
    f = ASSETS / name
    return f"data:{mime};base64," + base64.b64encode(f.read_bytes()).decode() if f.exists() else ""


LOGO = _data_uri("logo-64.png", "image/png")


def inject() -> None:
    st.markdown(CSS.replace("__BG__", _data_uri("bg.jpg", "image/jpeg")), unsafe_allow_html=True)


def logo_img(size: int = 36) -> str:
    return f'<img src="{LOGO}" alt="" width="{size}" height="{size}">' if LOGO else ""


def esc(x) -> str:
    return html.escape(str(x))


def kpi(label: str, value, sub: str = "", glow: str = "#38BDF8") -> str:
    if glow.startswith("rgba("):  # legacy callers passed translucent glows; use the solid hue as an accent dot
        parts = glow[5:-1].split(",")[:3]
        glow = f"rgb({','.join(parts)})"
    return (f'<div class="pl-kpi" style="--glow:{glow}"><div class="lbl"><span class="accent"></span>{esc(label)}'
            f'</div><div class="val">{esc(value)}</div><div class="sub">{esc(sub)}</div></div>')


def kpi_row(items: list[tuple]) -> None:
    cols = st.columns(len(items))
    for col, it in zip(cols, items):
        col.markdown(kpi(*it), unsafe_allow_html=True)


def badge(text: str, kind: str = "real") -> str:
    return f'<span class="pl-badge pl-{kind}">{esc(text)}</span>'


def section(title: str, sub: str = "") -> None:
    st.markdown(f'<div class="pl-section">{esc(title)}</div>' +
                (f'<div class="pl-section-sub">{esc(sub)}</div>' if sub else ""), unsafe_allow_html=True)


def lead(text: str) -> None:
    """One plain sentence or two at the top of a tab: what it is for."""
    st.markdown(f'<div class="pl-lead">{text}</div>', unsafe_allow_html=True)


def intro(question: str, answer: str, how: str = "") -> None:
    """Plain-English banner at the top of each tab: what this is and how to use it."""
    st.markdown(f'<div class="pl-intro"><div><div class="q">{esc(question)}</div><div class="a">{answer}</div>'
                + (f'<div class="how">{how}</div>' if how else "") + '</div></div>', unsafe_allow_html=True)


def steps(items: list[tuple[str, str]]) -> None:
    html_ = "".join(f'<div class="pl-step"><span class="n">{i}</span><span class="t">{esc(t)}</span>'
                    f'<div class="d">{esc(d)}</div></div>' for i, (t, d) in enumerate(items, start=1))
    st.markdown(f'<div class="pl-steps">{html_}</div>', unsafe_allow_html=True)


def verdict(kicker: str, winner: str, metric: str, explain: str, color: str) -> str:
    return (f'<div class="pl-verdict"><div class="k">{esc(kicker)}</div>'
            f'<div class="w" style="color:{color}">{esc(winner)}</div><div class="m">{esc(metric)}</div>'
            f'<div class="e">{esc(explain)}</div></div>')


def card(title: str, body_html: str) -> None:
    st.markdown(f'<div class="pl-card"><h4>{esc(title)}</h4>{body_html}</div>', unsafe_allow_html=True)


def working(message: str) -> str:
    """Thinking orb + dot-matrix indicator. Render into a placeholder ONLY while work runs."""
    dots = "".join(f'<span style="animation-delay:{(i % 8) * 0.12 + (i // 8) * 0.06:.2f}s"></span>'
                   for i in range(24))
    return (f'<div class="pl-work"><div class="pl-orb"></div><div class="pl-dots">{dots}</div>'
            f'<div><div style="font-weight:600">{esc(message)}</div>'
            f'<div class="pl-note">running real inference; this indicator disappears when work completes</div>'
            f'</div></div>')


def pipeline_chip(key: str) -> str:
    c = PIPELINE_COLORS[key]
    return (f'<span class="pl-badge" style="color:{c};border-color:{c}55;background:{c}14">'
            f'{key} · {esc(PIPELINE_SHORT[key])}</span>')
