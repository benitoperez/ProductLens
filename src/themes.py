"""Theme discovery for generative pipelines (B: Qwen3 4B, C: Claude), identical procedure for both.

Procedure per application (apps are never mixed):
1. Split the app's reviews into batches of `batch_size` (context-window bound); each review is
   truncated to `max_chars` characters (disclosed).
2. Each batch: the model proposes themes and assigns every review id to one dominant theme or
   "unassigned". Ids are short per-batch keys (r1..rN) mapped back locally, so the model never
   sees or can invent real feedback ids.
3. If there was more than one batch, a consolidation call merges the batch-level themes into a
   single app-level list. Assignment is inherited through the mapping.
4. Validation: unknown ids are discarded, unassigned/missing ids become "unassigned", unknown
   theme keys become "unassigned". All of these are counted.
"""
from __future__ import annotations

from typing import Callable

import pandas as pd

from src.clustering import UNASSIGNED
from src.config import PROMPT_DIR
from src.models.llm_base import CONSOLIDATION_SCHEMA, THEME_SCHEMA, BudgetExceeded, UsageLedger
from src.sentiment import format_batch

THEME_PROMPT = (PROMPT_DIR / "theme_discovery.md").read_text(encoding="utf-8")
CONSOLIDATE_PROMPT = (PROMPT_DIR / "theme_consolidation.md").read_text(encoding="utf-8")


def validate_theme_output(data: dict | None, keys: list[str]) -> tuple[dict, dict[str, str], dict]:
    """Return (themes_by_key, assignment key->theme_key, counters)."""
    counters = {"invalid_entries": 0, "missing_ids": 0, "unknown_theme_refs": 0}
    if not isinstance(data, dict):
        return {}, {k: UNASSIGNED for k in keys}, {**counters, "missing_ids": len(keys), "invalid_output": 1}
    themes = {}
    for t in data.get("themes") or []:
        if not isinstance(t, dict) or not str(t.get("theme_key", "")).strip():
            counters["invalid_entries"] += 1
            continue
        tk = str(t["theme_key"]).strip()
        if tk.lower() == UNASSIGNED:
            continue
        themes[tk] = {"theme_name": str(t.get("theme_name", tk)).strip() or tk,
                      "theme_description": str(t.get("theme_description", "")).strip(),
                      "keywords": [str(k) for k in (t.get("keywords") or []) if str(k).strip()][:8],
                      "representative_ids": [str(r) for r in (t.get("representative_ids") or [])]}
    valid = set(keys)
    assign: dict[str, str] = {}
    for a in data.get("assignments") or []:
        if not isinstance(a, dict):
            counters["invalid_entries"] += 1
            continue
        k, tk = str(a.get("id", "")).strip(), str(a.get("theme_key", "")).strip()
        if k not in valid or k in assign:
            counters["invalid_entries"] += 1
            continue
        if tk.lower() == UNASSIGNED:
            assign[k] = UNASSIGNED
        elif tk in themes:
            assign[k] = tk
        else:
            counters["unknown_theme_refs"] += 1
            assign[k] = UNASSIGNED
    for k in keys:
        if k not in assign:
            counters["missing_ids"] += 1
            assign[k] = UNASSIGNED
    for tk, t in themes.items():  # representative ids must belong to the theme
        t["representative_ids"] = [r for r in t["representative_ids"] if assign.get(r) == tk][:3]
    return themes, assign, counters


def discover_themes_llm(llm, df: pd.DataFrame, prefix: str, batch_size: int = 40, max_chars: int = 500,
                        ledger: UsageLedger | None = None, log: Callable[[str], None] = lambda s: None,
                        cost_fn=None) -> tuple[pd.DataFrame, list[dict], dict]:
    """df must contain a single application's reviews."""
    ledger = ledger or UsageLedger()
    fids = df["feedback_id"].tolist()
    texts = df["cleaned_feedback_text"].tolist()
    batch_themes: dict[str, dict] = {}
    fid_theme: dict[str, str] = {}
    meta = {"batches": 0, "batch_size": batch_size, "max_chars": max_chars, "truncated_reviews":
            int(sum(len(t) > max_chars for t in texts)), "missing_ids": 0, "invalid_entries": 0,
            "unknown_theme_refs": 0, "failed_batches": 0, "consolidated": False, "consolidation_failed": False,
            "budget_hit": False}
    product = df["product_name"].iloc[0] if len(df) else ""
    for b, start in enumerate(range(0, len(fids), batch_size), start=1):
        b_fids, b_txt = fids[start:start + batch_size], texts[start:start + batch_size]
        body, keys = format_batch(b_txt, max_chars=max_chars)
        user = f"App: {product}\nBatch of {len(keys)} reviews:\n\n{body}"
        try:
            res = llm.complete_json(THEME_PROMPT, user, THEME_SCHEMA, max_tokens=40 * len(keys) + 1500)
        except BudgetExceeded as exc:
            log(str(exc))
            meta["budget_hit"] = True
            for f in fids[start:]:
                fid_theme[f] = "not_run_budget"
            break
        ledger.add(res, cost_fn(res) if cost_fn else 0.0)
        meta["batches"] += 1
        if res.data is None:
            meta["failed_batches"] += 1
        themes, assign, c = validate_theme_output(res.data, keys)
        for k in ("missing_ids", "invalid_entries", "unknown_theme_refs"):
            meta[k] += c.get(k, 0)
        ledger.invalid_outputs += c.get("invalid_entries", 0) + c.get("invalid_output", 0)
        key_to_fid = dict(zip(keys, b_fids))
        local = {}
        for i, (tk, t) in enumerate(themes.items(), start=1):
            gk = f"b{b}t{i}"
            local[tk] = gk
            batch_themes[gk] = {**t, "representative_ids": [key_to_fid[r] for r in t["representative_ids"]]}
        for k, f in key_to_fid.items():
            fid_theme[f] = local.get(assign[k], UNASSIGNED)
        log(f"themes {product}: batch {b} ({min(start + batch_size, len(fids))}/{len(fids)})")

    sizes = pd.Series(fid_theme).value_counts().to_dict()
    mapping = {gk: gk for gk in batch_themes}
    final_meta: dict[str, dict] = {gk: dict(t) for gk, t in batch_themes.items()}
    if meta["batches"] > 1 and len(batch_themes) > 1 and not meta["budget_hit"]:
        lines = [f"{gk}: {t['theme_name']} - {t['theme_description']} ({sizes.get(gk, 0)} reviews; keywords: "
                 f"{', '.join(t['keywords'][:5])})" for gk, t in batch_themes.items()]
        user = f"App: {product}\nInput themes from {meta['batches']} batches:\n" + "\n".join(lines)
        try:
            res = llm.complete_json(CONSOLIDATE_PROMPT, user, CONSOLIDATION_SCHEMA,
                                    max_tokens=30 * len(batch_themes) + 2000)
            ledger.add(res, cost_fn(res) if cost_fn else 0.0)
        except BudgetExceeded as exc:
            log(str(exc))
            meta["budget_hit"] = True
            res = None
        if res is not None and isinstance(res.data, dict) and res.data.get("themes"):
            cons = {str(t.get("theme_id")): t for t in res.data["themes"] if isinstance(t, dict)}
            new_map = {}
            for m in res.data.get("mapping") or []:
                if isinstance(m, dict) and str(m.get("input_key")) in batch_themes and str(m.get("theme_id")) in cons:
                    new_map[str(m["input_key"])] = str(m["theme_id"])
            for gk in batch_themes:  # unmapped input themes survive as their own theme
                new_map.setdefault(gk, gk)
            final_meta = {}
            for gk, target in new_map.items():
                if target in cons:
                    c = cons[target]
                    fm = final_meta.setdefault(target, {"theme_name": str(c.get("theme_name", target)),
                                                        "theme_description": str(c.get("theme_description", "")),
                                                        "keywords": [str(k) for k in c.get("keywords") or []][:8],
                                                        "representative_ids": []})
                else:
                    fm = final_meta.setdefault(target, {**batch_themes[gk], "representative_ids": []})
                fm["representative_ids"].extend(batch_themes[gk]["representative_ids"])
            mapping = new_map
            meta["consolidated"] = True
        else:
            meta["consolidation_failed"] = True

    out_rows, themes_out = [], {}
    for f in fids:
        gk = fid_theme.get(f, UNASSIGNED)
        tid = UNASSIGNED if gk in (UNASSIGNED, "not_run_budget") else f"{prefix}-{mapping.get(gk, gk)}"
        out_rows.append({"feedback_id": f, "theme_id": tid if gk != "not_run_budget" else "not_run_budget"})
    assign_df = pd.DataFrame(out_rows)
    for key, fm in final_meta.items():
        tid = f"{prefix}-{key}"
        members = assign_df.loc[assign_df["theme_id"] == tid, "feedback_id"].tolist()
        if not members:
            continue
        reps = [r for r in dict.fromkeys(fm["representative_ids"]) if r in members][:3] or members[:2]
        themes_out[tid] = {"theme_id": tid, "theme_name": fm["theme_name"],
                           "theme_description": fm["theme_description"], "keywords": fm["keywords"],
                           "associated_feedback_ids": members, "representative_feedback_ids": reps}
    return assign_df, list(themes_out.values()), meta
