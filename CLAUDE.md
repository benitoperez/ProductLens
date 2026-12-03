# ProductLens: notes for AI coding agents

Local-first Streamlit app + reproducible benchmark comparing three AI architectures on customer-feedback analysis.

## Run
- Env: `.venv` (Python 3.12). Windows: `.venv\Scripts\activate`.
- App: `streamlit run app.py`
- Tests: `python -m pytest tests -q` (live tests opt-in: `PRODUCTLENS_LIVE_TESTS=1`)
- Benchmark: `python scripts/run_benchmark.py --mode quick|full --pipelines A B C [--authorize-hosted]`
- Reports (no inference): `python scripts/generate_report.py`

## Layout
- `src/config.py` single source of truth for apps, model ids, pricing, weights, scenarios.
- Pipelines: `src/benchmarking.py` (PipelineA/B/C, run records, resume, thermal cool-down).
- Tasks: `src/sentiment.py`, `src/themes.py` (LLM), `src/clustering.py` (HDBSCAN). Prompts in `prompts/`.
- Scoring: `src/opportunities.py` (Opportunity Signal Score + sensitivity). Stats: `src/statistics.py`, `src/evaluation.py`.
- Aggregation: `src/analysis.py` -> `src/reporting.py` (charts) + `src/report_text.py` (Markdown).
- UI: `app.py`, `src/ui/` (styles, Plotly charts, data access).

## Non-negotiable rules
- Never fabricate reviews, measurements or human labels. Missing values render as PENDING.
- Only `src/labeling.save_label` writes human labels, and only from a user click.
- Pipeline A must never receive Claude output during the independent comparison (hybrid lives in `src/hybrid.py`).
- Accuracy/F1 only on human-labeled reviews; everything else is agreement.
- Never commit `.env`, `*.env`, API keys or user uploads (`data/raw/uploads/`, `outputs/analyses/`).
- Hosted calls require an API key AND explicit authorization; all go through `SpendGuard`.
- The host laptop GPU runs hot: keep the cool-down guard; do not run tests and benchmarks concurrently.
