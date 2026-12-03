"""OPTIONAL hybrid analysis, run after the independent benchmark.

Claude reads Pipeline A's statistically discovered clusters (names, scores, verbatim evidence) and
writes an opportunity brief per theme. Results are stored separately and NEVER fed back into
Pipeline A's benchmark predictions, themes or scores.
"""
from __future__ import annotations

import pandas as pd

from src import config as C
from src.models.hosted_llm import ClaudeLLM
from src.models.llm_base import OPPORTUNITY_SCHEMA, BudgetExceeded, UsageLedger
from src.sentiment import escape_review
from src.storage import read_json, write_json

PROMPT = (C.PROMPT_DIR / "opportunity_analysis.md").read_text(encoding="utf-8")


def hybrid_path(pipeline: str, app: str):
    return C.BENCH_DIR / f"hybrid_{pipeline}_{app}.json"


def interpret(llm: ClaudeLLM, app_df: pd.DataFrame, ranking: list[dict], themes: list[dict], pipeline: str = "A",
              top_n: int = 5, n_quotes: int = 6) -> dict:
    app = app_df["product_id"].iloc[0]
    by_id = app_df.set_index("feedback_id")
    tmeta = {t["theme_id"]: t for t in themes}
    ledger = UsageLedger()
    out = {"pipeline_source": pipeline, "interpreter": llm.model, "label": "HYBRID (not part of the independent "
           "benchmark)", "themes": []}
    for r in ranking[:top_n]:
        t = tmeta.get(r["theme_id"])
        if not t:
            continue
        ids = list(dict.fromkeys(t.get("representative_feedback_ids", []) + t.get("associated_feedback_ids", [])))
        quotes = [by_id.loc[i, "cleaned_feedback_text"] for i in ids[:n_quotes] if i in by_id.index]
        evidence = "\n".join(f'<review id="q{j + 1}">{escape_review(q, 600)}</review>' for j, q in enumerate(quotes))
        user = (f"App: {app_df['product_name'].iloc[0]}\nTheme: {t['theme_name']}\nKeywords: "
                f"{', '.join(t.get('keywords', []))}\nMeasured: {r['n_reviews']} reviews "
                f"({r['share']:.1%} of analyzed), {r['negativity']:.0%} negative, Opportunity Signal Score "
                f"{r['score']:.1f}/100.\nEvidence:\n{evidence}")
        try:
            res = llm.complete_json(PROMPT, user, OPPORTUNITY_SCHEMA, max_tokens=1200)
        except BudgetExceeded as exc:
            out["stopped"] = str(exc)
            break
        ledger.add(res, llm.call_cost(res))
        out["themes"].append({"theme_id": t["theme_id"], "theme_name": t["theme_name"], "brief": res.data,
                              "error": res.error, "evidence_ids": ids[:n_quotes]})
    out["usage"] = ledger.as_dict()
    write_json(hybrid_path(pipeline, app), out)
    return out


def load_hybrid(pipeline: str, app: str) -> dict | None:
    return read_json(hybrid_path(pipeline, app), None)
