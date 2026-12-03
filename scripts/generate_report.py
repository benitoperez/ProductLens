"""Regenerate charts + all written deliverables from saved results (no model inference).

    python scripts/generate_report.py

Writes outputs/charts/*.png|svg, outputs/reports/results.json and the four Markdown documents.
Any section whose inputs do not exist yet is explicitly marked PENDING; nothing is filled in.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src import config as C  # noqa: E402
from src.analysis import build_results  # noqa: E402
from src.reporting import make_all_charts  # noqa: E402
from src.report_text import educational_brief, experiment_report, linkedin_post, portfolio_case_study  # noqa: E402
from src.storage import write_json  # noqa: E402


def update_readme(res: dict) -> None:
    """Replace the README findings block with measured results (or a pending note)."""
    from src.report_text import finding_lines

    readme = C.ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    start, end = "<!-- FINDINGS:START -->", "<!-- FINDINGS:END -->"
    if start not in text or end not in text:
        return
    lines = finding_lines(res)
    n_lab = res["human"]["n_labeled"]
    body = ("\n".join(f"- {l}" for l in lines) if lines else "- Pending benchmark results.")
    if n_lab < 30:
        body += f"\n- Accuracy results pending: {n_lab}/30 human labels completed."
    hyp = "; ".join(f"{h}: {v['status']}" for h, v in res.get("hypotheses", {}).items())
    body += f"\n- Hypotheses: {hyp}.\n\nCharts: `outputs/charts/`. Full analysis: `outputs/reports/EXPERIMENT_REPORT.md`."
    new = text.split(start)[0] + start + "\n" + body + "\n" + end + text.split(end)[1]
    readme.write_text(new, encoding="utf-8")


def main() -> None:
    res = build_results()
    if res.get("status") == "no_dataset":
        print("No dataset. Run scripts/collect_reviews.py first.")
        return
    charts = make_all_charts(res)
    slim = {k: v for k, v in res.items() if k not in ("h4_subset",)}
    write_json(C.REPORT_DIR / "results.json", slim)
    docs = {"EXPERIMENT_REPORT.md": experiment_report(res, charts),
            "EDUCATIONAL_BRIEF.md": educational_brief(res),
            "PORTFOLIO_CASE_STUDY.md": portfolio_case_study(res),
            "LINKEDIN_POST.md": linkedin_post(res)}
    for name, text in docs.items():
        (C.REPORT_DIR / name).write_text(text, encoding="utf-8")
    update_readme(res)
    print(f"Charts: {len(charts)} -> {C.CHART_DIR}")
    print(f"Reports -> {C.REPORT_DIR}: {', '.join(docs)}")
    print(f"Human labels: {res['human']['n_labeled']}/{res['human']['n_target']}; pipelines with results: "
          f"{res.get('pipelines_available')}; benchmark runs: {res.get('n_runs')}")


if __name__ == "__main__":
    main()
