"""Dark analytical-terminal theme: blurred infrastructure-style backdrop, liquid-glass tabs,
translucent cards, restrained glow. Animations are only rendered while real work is running.

The background is pure CSS (layered radial gradients that read as out-of-focus server-rack
lights behind frosted glass) so no stock imagery is bundled. Respects prefers-reduced-motion.
"""
from __future__ import annotations

import html

import streamlit as st

from src.config import PIPELINE_COLORS, PIPELINE_SHORT

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
:root{
  --bg:#05070d; --panel:rgba(17,24,39,.55); --panel-strong:rgba(17,24,39,.78); --border:rgba(148,163,184,.16);
  --border-strong:rgba(148,163,184,.28); --text:#E5E7EB; --muted:#94A3B8; --faint:#64748B;
  --a:#38BDF8; --b:#A78BFA; --c:#F59E0B; --human:#34D399; --neg:#F87171; --pos:#34D399; --neu:#CBD5E1;
  --radius:16px;
}
html, body, [data-testid="stAppViewContainer"]{ background:var(--bg) !important; color:var(--text);
  font-family:'Inter',system-ui,sans-serif; }
[data-testid="stAppViewContainer"]::before{
  content:""; position:fixed; inset:-10%; z-index:0; pointer-events:none; filter:blur(48px) saturate(115%);
  background:
    radial-gradient(18% 30% at 8% 18%, rgba(56,189,248,.30), transparent 70%),
    radial-gradient(14% 24% at 22% 70%, rgba(14,165,233,.12), transparent 70%),
    radial-gradient(20% 34% at 86% 14%, rgba(167,139,250,.26), transparent 70%),
    radial-gradient(16% 26% at 74% 82%, rgba(245,158,11,.10), transparent 70%),
    repeating-linear-gradient(90deg, rgba(148,163,184,.07) 0 3px, transparent 3px 140px),
    repeating-linear-gradient(0deg, rgba(56,189,248,.10) 0 2px, transparent 2px 9px, transparent 9px 64px),
    repeating-linear-gradient(0deg, rgba(56,189,248,.045) 0 1px, transparent 1px 22px),
    linear-gradient(180deg, #070b16 0%, #05070d 60%, #04060a 100%);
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
  box-shadow:inset 0 1px 0 rgba(255,255,255,.18), 0 0 18px rgba(56,189,248,.18); }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"]{ display:none; }
.stTabs [role="tablist"]{ border-bottom:none !important; display:flex; align-items:center; }
.stTabs [data-testid="stTab"]{ display:flex; align-items:center; cursor:pointer; border:none !important; }
.stTabs [data-testid="stTab"] p{ font-weight:500; font-size:.92rem; }
/* quiet multiselect chips */
[data-testid="stMultiSelectTagsContainer"] span[data-tag]{ background:rgba(56,189,248,.12) !important;
  color:#BAE6FD !important; border:1px solid rgba(56,189,248,.28) !important; border-radius:8px !important; }

/* glass cards */
.pl-card{ background:var(--panel); border:1px solid var(--border); border-radius:var(--radius);
  padding:18px 20px; backdrop-filter:blur(16px) saturate(140%);
  box-shadow:inset 0 1px 0 rgba(255,255,255,.05), 0 8px 24px rgba(0,0,0,.28); margin-bottom:14px; }
.pl-card h4{ margin:0 0 6px 0; font-size:.98rem; }
.pl-kpi{ background:var(--panel); border:1px solid var(--border); border-radius:var(--radius); padding:16px 18px;
  backdrop-filter:blur(16px); position:relative; overflow:hidden; min-height:104px; }
.pl-kpi::after{ content:""; position:absolute; inset:auto -30% -60% auto; width:160px; height:160px;
  background:radial-gradient(circle, var(--glow,rgba(56,189,248,.18)), transparent 70%); }
.pl-kpi .lbl{ font-size:.74rem; text-transform:uppercase; letter-spacing:.08em; color:var(--muted); }
.pl-kpi .val{ font-size:1.7rem; font-weight:650; color:#F8FAFC; margin-top:4px; font-variant-numeric:tabular-nums; }
.pl-kpi .sub{ font-size:.78rem; color:var(--faint); margin-top:2px; }
.pl-badge{ display:inline-block; padding:2px 10px; border-radius:999px; font-size:.72rem; font-weight:600;
  border:1px solid currentColor; margin-right:6px; letter-spacing:.02em; }
.pl-real{ color:#34D399; } .pl-syn{ color:#F472B6; } .pl-up{ color:#FBBF24; } .pl-proj{ color:#94A3B8; }
.pl-pending{ color:#FBBF24; }
.pl-quote{ border-left:2px solid var(--border-strong); padding:6px 12px; margin:8px 0; color:#CBD5E1;
  font-size:.9rem; background:rgba(255,255,255,.02); border-radius:0 10px 10px 0; }
.pl-hero{ display:flex; align-items:center; gap:16px; margin-bottom:6px; }
.pl-hero .title{ font-size:1.55rem; font-weight:700; color:#F8FAFC; }
.pl-hero .tag{ color:var(--muted); font-size:.9rem; }
.pl-section{ font-size:.78rem; text-transform:uppercase; letter-spacing:.12em; color:var(--faint);
  margin:22px 0 8px; }
.pl-note{ font-size:.8rem; color:var(--muted); }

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
  box-shadow:0 0 16px rgba(56,189,248,.18); transform:translateY(-1px); }
.stButton>button[kind="primary"]{ background:linear-gradient(180deg, rgba(56,189,248,.35), rgba(56,189,248,.15));
  border-color:rgba(56,189,248,.55); }
[data-testid="stDataFrame"], [data-testid="stTable"]{ border:1px solid var(--border); border-radius:12px; }
[data-testid="stExpander"]{ background:var(--panel); border:1px solid var(--border) !important; border-radius:14px; }
[data-testid="stMetric"]{ background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:12px 14px; }
div[data-baseweb="select"]>div, .stTextInput input, .stNumberInput input, .stTextArea textarea{
  background:rgba(15,23,42,.7) !important; border-color:var(--border-strong) !important; }
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


def kpi(label: str, value, sub: str = "", glow: str = "rgba(56,189,248,.18)") -> str:
    return (f'<div class="pl-kpi" style="--glow:{glow}"><div class="lbl">{esc(label)}</div>'
            f'<div class="val">{esc(value)}</div><div class="sub">{esc(sub)}</div></div>')


def kpi_row(items: list[tuple]) -> None:
    cols = st.columns(len(items))
    for col, it in zip(cols, items):
        col.markdown(kpi(*it), unsafe_allow_html=True)


def badge(text: str, kind: str = "real") -> str:
    return f'<span class="pl-badge pl-{kind}">{esc(text)}</span>'


def section(title: str) -> None:
    st.markdown(f'<div class="pl-section">{esc(title)}</div>', unsafe_allow_html=True)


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
