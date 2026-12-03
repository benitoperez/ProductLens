"""Interactive dark-theme Plotly charts for the app (exports use src/reporting.py instead)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import PIPELINE_COLORS, PIPELINE_SHORT

SENT_COLORS = {"negative": "#F87171", "neutral": "#CBD5E1", "positive": "#34D399"}
FONT = dict(family="Inter, system-ui, sans-serif", color="#CBD5E1", size=12)


def base(fig: go.Figure, title: str = "", height: int = 360, **kw) -> go.Figure:
    fig.update_layout(title=dict(text=title, font=dict(size=14, color="#F1F5F9"), x=0, xanchor="left"),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,23,42,.35)", font=FONT, height=height,
                      margin=dict(l=10, r=10, t=46 if title else 16, b=10),
                      legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.18), **kw)
    fig.update_xaxes(gridcolor="rgba(148,163,184,.10)", zerolinecolor="rgba(148,163,184,.2)", linecolor="rgba(148,163,184,.25)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,.10)", zerolinecolor="rgba(148,163,184,.2)", linecolor="rgba(148,163,184,.25)")
    return fig


def _rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def sentiment_stack(df: pd.DataFrame, by: str, title: str) -> go.Figure:
    """df has columns [by, sentiment_label]; stacked horizontal 100% bars."""
    ct = pd.crosstab(df[by], df["sentiment_label"], normalize="index").reindex(
        columns=["negative", "neutral", "positive"], fill_value=0) * 100
    fig = go.Figure()
    for lab in ["negative", "neutral", "positive"]:
        fig.add_bar(y=ct.index.astype(str), x=ct[lab], name=lab, orientation="h",
                    marker=dict(color=_rgba(SENT_COLORS[lab], .85), line=dict(width=0)),
                    hovertemplate="%{y}: %{x:.1f}%<extra>" + lab + "</extra>")
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title="Share of reviews (%)", range=[0, 100])
    return base(fig, title, height=max(220, 60 + 46 * len(ct)))


def donut(counts: pd.Series, title: str) -> go.Figure:
    fig = go.Figure(go.Pie(labels=counts.index, values=counts.values, hole=.66, sort=False,
                           marker=dict(colors=[SENT_COLORS.get(k, "#64748B") for k in counts.index],
                                       line=dict(color="#05070d", width=2)), textinfo="percent"))
    return base(fig, title, height=300, showlegend=True)


def bars(x, y, title: str, color: str = "#38BDF8", xtitle: str = "", ytitle: str = "", horizontal=False,
         text=None) -> go.Figure:
    fig = go.Figure()
    kw = dict(marker=dict(color=_rgba(color, .75), line=dict(color=color, width=1)), text=text,
              textposition="outside")
    fig.add_bar(**({"y": x, "x": y, "orientation": "h"} if horizontal else {"x": x, "y": y}), **kw)
    fig.update_xaxes(title=xtitle)
    fig.update_yaxes(title=ytitle)
    if horizontal:
        fig.update_yaxes(autorange="reversed")
    return base(fig, title, height=max(300, 40 + 30 * len(x)) if horizontal else 340)


def trend(df: pd.DataFrame, title: str) -> go.Figure:
    d = df.copy()
    d["date"] = pd.to_datetime(d["review_date"], errors="coerce", utc=True).dt.tz_convert(None).dt.to_period("W") \
        .dt.start_time
    g = d.dropna(subset=["date"]).groupby(["date", "sentiment_label"]).size().unstack(fill_value=0)
    fig = go.Figure()
    for lab in ["negative", "neutral", "positive"]:
        if lab in g:
            fig.add_scatter(x=g.index, y=g[lab], name=lab, mode="lines", stackgroup="one",
                            line=dict(color=SENT_COLORS[lab], width=1.5), fillcolor=_rgba(SENT_COLORS[lab], .25))
    fig.update_yaxes(title="Reviews per week")
    return base(fig, title)


def accuracy_ci(ov: dict) -> go.Figure:
    keys = sorted(ov)
    fig = go.Figure()
    for k in keys:
        a = ov[k]["accuracy"] * 100
        fig.add_bar(x=[PIPELINE_SHORT[k]], y=[a], name=PIPELINE_SHORT[k],
                    marker=dict(color=_rgba(PIPELINE_COLORS[k], .7), line=dict(color=PIPELINE_COLORS[k], width=1.2)),
                    error_y=dict(type="data", symmetric=False, array=[ov[k]["ci_high"] * 100 - a],
                                 arrayminus=[a - ov[k]["ci_low"] * 100], color="#E2E8F0", thickness=1.4, width=8),
                    text=[f"{a:.0f}%"], textposition="inside",
                    hovertemplate=f"{PIPELINE_SHORT[k]}: %{{y:.1f}}% (95% CI {ov[k]['ci_low']:.0%}-{ov[k]['ci_high']:.0%})<extra></extra>")
    fig.update_yaxes(title="Accuracy vs human labels (%)", range=[0, 105])
    return base(fig, f"Sentiment accuracy, 95% Wilson CI (n={ov[keys[0]]['n']})", showlegend=False)


def confusion(cm: list[list[int]], labels: list[str], pred_labels: list[str], title: str, color: str) -> go.Figure:
    z = np.array(cm)
    if z[:, -1].sum() == 0:
        z, pred_labels = z[:, :-1], pred_labels[:-1]
    fig = go.Figure(go.Heatmap(z=z, x=pred_labels, y=labels, text=z, texttemplate="%{text}",
                               colorscale=[[0, "rgba(15,23,42,.6)"], [1, color]], showscale=False))
    fig.update_xaxes(title="Predicted")
    fig.update_yaxes(title="Human", autorange="reversed")
    return base(fig, title, height=300)


def by_pipeline_bar(df: pd.DataFrame, x: str, y: str, title: str, ytitle: str, log=False, err_lo=None,
                    err_hi=None) -> go.Figure:
    fig = go.Figure()
    for k, g in df.groupby("pipeline"):
        kw = {}
        if err_lo and err_hi:
            kw["error_y"] = dict(type="data", symmetric=False, array=(g[err_hi] - g[y]).tolist(),
                                 arrayminus=(g[y] - g[err_lo]).tolist(), color="#E2E8F0", thickness=1.2)
        fig.add_bar(x=g[x].astype(str), y=g[y], name=PIPELINE_SHORT[k],
                    marker=dict(color=_rgba(PIPELINE_COLORS[k], .7), line=dict(color=PIPELINE_COLORS[k], width=1)), **kw)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title=ytitle, type="log" if log else "linear")
    return base(fig, title)


def scaling(df: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure()
    for k, g in df.sort_values("sample_size").groupby("pipeline"):
        c = PIPELINE_COLORS[k]
        fig.add_scatter(x=g["sample_size"], y=g["max_s"], mode="lines", line=dict(width=0), showlegend=False,
                        hoverinfo="skip")
        fig.add_scatter(x=g["sample_size"], y=g["min_s"], mode="lines", line=dict(width=0), fill="tonexty",
                        fillcolor=_rgba(c, .15), showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=g["sample_size"], y=g["median_s"], mode="lines+markers", name=PIPELINE_SHORT[k],
                        line=dict(color=c, width=2.4), marker=dict(size=8))
    fig.update_xaxes(title="Sample size (reviews)")
    fig.update_yaxes(title="Processing time (s, log)", type="log")
    return base(fig, title)


def trials_strip(runs: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure()
    for k, g in runs.groupby("pipeline"):
        fig.add_box(x=g["sample_size"].astype(str), y=g["total_processing_time"], name=PIPELINE_SHORT[k],
                    boxpoints="all", jitter=.4, pointpos=0, marker=dict(color=PIPELINE_COLORS[k], size=6),
                    line=dict(color=PIPELINE_COLORS[k], width=1), fillcolor=_rgba(PIPELINE_COLORS[k], .12))
    fig.update_layout(boxmode="group")
    fig.update_xaxes(title="Sample size")
    fig.update_yaxes(title="Processing time per trial (s, log)", type="log")
    return base(fig, title)


def cost_curve(costs: dict, title: str) -> go.Figure:
    ns = np.array([100, 1_000, 10_000, 100_000])
    fig = go.Figure()
    for k, v in costs.items():
        per = v["api_usd_per_review"] + v["electricity_usd_per_review_assumed"]
        if per <= 0:
            continue
        fig.add_scatter(x=ns, y=per * ns, mode="lines+markers", name=PIPELINE_SHORT[k] +
                        (" · API (measured tokens)" if k == "C" else " · electricity (assumed W)"),
                        line=dict(color=PIPELINE_COLORS[k], width=2.2, dash="solid" if k == "C" else "dot"))
    fig.update_xaxes(title="Reviews processed (projected)", type="log")
    fig.update_yaxes(title="Marginal cost (USD, log)", type="log")
    return base(fig, title)


def score_components(r: pd.DataFrame, weights: dict, title: str) -> go.Figure:
    fig = go.Figure()
    cols = {"frequency": "#38BDF8", "negativity": "#F87171", "recency": "#A3A3A3"}
    for comp, c in cols.items():
        fig.add_bar(y=r["theme_name"].str.slice(0, 48), x=100 * weights[comp] * r[comp].fillna(0), name=comp,
                    orientation="h", marker=dict(color=_rgba(c, .75), line=dict(width=0)))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Opportunity Signal Score contribution (0-100)", range=[0, 100])
    return base(fig, title, height=max(260, 70 + 34 * len(r)))


def rank_bump(sens: pd.DataFrame, scenarios: list[str], title: str) -> go.Figure:
    fig = go.Figure()
    palette = ["#38BDF8", "#A78BFA", "#F59E0B", "#34D399", "#F472B6", "#FB7185", "#22D3EE", "#FACC15"]
    for i, (_, row) in enumerate(sens.head(8).iterrows()):
        fig.add_scatter(x=scenarios, y=[row[s] for s in scenarios], mode="lines+markers",
                        name=str(row["theme_name"])[:36], line=dict(color=palette[i % len(palette)], width=2))
    fig.update_yaxes(title="Rank (1 = highest)", autorange="reversed", dtick=1)
    return base(fig, title, height=380)


def hybrid_curve(rows: list[dict], pick: dict) -> go.Figure:
    """Accuracy vs share of reviews escalated from the specialized model to Claude."""
    col = PIPELINE_COLORS["C"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[100 * r["share_escalated"] for r in rows], y=[100 * r["accuracy"] for r in rows],
                             mode="lines+markers", line=dict(color=col, width=2, shape="hv"), marker=dict(size=6, color=col),
                             customdata=[r["usd_per_1k"] for r in rows],
                             hovertemplate="%{x:.0f}% to Claude: %{y:.0f}% accurate, $%{customdata:.2f}/1k<extra></extra>"))
    fig.add_trace(go.Scatter(x=[100 * pick["share_escalated"]], y=[100 * pick["accuracy"]], mode="markers",
                             marker=dict(size=15, color="rgba(255,255,255,.95)", line=dict(color=col, width=3)),
                             hoverinfo="skip"))
    base(fig, "", height=260, showlegend=False)
    fig.update_xaxes(title="% of reviews sent to Claude", range=[-3, 103])
    fig.update_yaxes(title="Accuracy (%)", range=[75, 103])
    return fig
