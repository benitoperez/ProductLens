# ProductLens

[![Docker build](https://github.com/benitoperez/ProductLens/actions/workflows/docker.yml/badge.svg)](https://github.com/benitoperez/ProductLens/actions/workflows/docker.yml)

**AI product intelligence and model benchmarking.** ProductLens turns public customer reviews into ranked,
evidence-backed product opportunities, and uses that real workload to measure the practical trade-offs between three AI
architectures: specialized ML models, a small local LLM, and a frontier hosted LLM.

> Exploratory research and educational project. Not a production SaaS platform or a formal academic study.

## What the app does

Import customer reviews, analyze them with the model that fits your budget, and get a ranked list of what to fix,
ready to send to Jira.

| Tab | What you can do |
|---|---|
| **1. Import reviews** | Upload a CSV, load an [Apify](https://apify.com) dataset (output of any scraper: Instagram comments, App Store, Trustpilot, Google Maps, ...), fetch the newest reviews for any Google Play app, or use the 900-review sample. Columns are matched automatically and can be corrected |
| **2. Analyze** | Pick a mode: **Specialized model** (fastest, nearly free), **Local LLM** (nothing leaves your computer), **Claude** (most accurate) or **Balanced** (specialized model first, Claude re-checks only the reviews it is unsure about). Each mode shows its measured accuracy, cost and speed. Claude calls need an API key, explicit consent and a spend limit |
| **3. Priorities** | Issues ranked by a 0 to 100 priority score (how common, how negative, how recent; weights adjustable), real review quotes behind each, and a **Draft Jira ticket** button: edit the draft, then send it to Jira, download it or copy it |
| **All reviews** | Every review with each model's sentiment and issue; disagreement filter; CSV export; hand-labeling mode for accuracy testing |
| **Compare models** | The benchmark: accuracy against 30 hand-labeled reviews with confidence intervals and significance tests, speed, cost, the Balanced cost/accuracy slider, hypotheses and run history |

### Jira and Apify setup (optional)

Add to `.env` (never committed):

```
JIRA_URL=https://yoursite.atlassian.net
JIRA_EMAIL=you@example.com
JIRA_API_TOKEN=...          # https://id.atlassian.com/manage-profile/security/api-tokens
JIRA_PROJECT_KEY=KAN
APIFY_TOKEN=...             # only needed for private datasets
```

Tickets are only created when you click **Send to Jira** on a draft. Without these settings the button becomes
**Preview in Jira**, which shows the ticket as it would appear in Jira and the exact API request, without sending anything.

Screenshots: `outputs/screenshots/` (captured from the running app). To take your own: `streamlit run app.py`, then
use your browser's screenshot tool on each tab.

## Architecture

```mermaid
flowchart TB
  subgraph Ingest
    GP[Google Play public reviews<br/>google-play-scraper] --> N[Normalize, mask PII,<br/>dedupe, freeze dataset]
    CSV[CSV upload] --> N
  end
  N --> DS[(experiment_dataset.csv<br/>+ manifest + hash)]
  DS --> A[Pipeline A: Specialized ML<br/>RoBERTa sentiment<br/>Qwen3-Embedding + PCA + HDBSCAN<br/>TF-IDF keywords]
  DS --> B[Pipeline B: Local LLM<br/>Qwen3 4B via Ollama<br/>JSON-schema output]
  DS --> Cc[Pipeline C: Frontier LLM<br/>Claude Sonnet 5.5 API<br/>structured output + spend guard]
  A --> S[Deterministic Opportunity Signal Score<br/>+ sensitivity analysis, per app]
  B --> S
  Cc --> S
  A & B & Cc --> R[(benchmark_runs.jsonl<br/>predictions, themes,<br/>timings, tokens, memory)]
  H[Blind human labels, n=30] --> E[Evaluation: accuracy, Wilson CI,<br/>McNemar + Holm, bootstrap, effect sizes]
  R --> E --> UI[Streamlit app] & REP[Reports + charts]
  S --> UI
```

## Model comparison

| | Pipeline A: Specialized ML | Pipeline B: Local LLM | Pipeline C: Frontier LLM |
|---|---|---|---|
| Sentiment | [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) | [`qwen3:4b`](https://ollama.com/library/qwen3) (Q4_K_M) | `claude-sonnet-5-5` ([models](https://docs.claude.com/en/docs/about-claude/models)) |
| Themes | [`Qwen/Qwen3-Embedding-0.6B`](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) + [HDBSCAN](https://hdbscan.readthedocs.io) | same Qwen3 4B, batched + consolidated | same Claude model, batched + consolidated |
| Runs | locally (GPU if available) | locally via Ollama | Anthropic API |
| Marginal cost | electricity only | electricity only | per token |

All three receive identical records, label definitions and output schema, and feed the same scoring code.

## Experimental methodology

Five pre-stated hypotheses (frontier accuracy, specialized efficiency, unit economics, nuance, theme usefulness), each
classified Supported / Not supported / Inconclusive from measurements. The seven statistical principles:
stratified seeded sampling, independent blind human labels (n=30, single annotator), controlled variables, repeated
warm timing trials, 95% Wilson confidence intervals, exact McNemar tests with Holm correction, and effect sizes judged
for practical significance. Full write-up: [`outputs/reports/EXPERIMENT_REPORT.md`](outputs/reports/EXPERIMENT_REPORT.md).

## Findings

<!-- FINDINGS:START -->
- Sentiment accuracy on 30 independently human-labeled reviews: Frontier LLM (Claude Sonnet 5.5) 100% (95% CI 89% to 100%), Specialized ML 83% (95% CI 66% to 93%), Local LLM (Qwen3 4B) 77% (95% CI 59% to 88%).
- Statistically significant pairwise differences after Holm correction: B vs C.
- Median end-to-end throughput at n=900: Specialized ML 103.30 reviews/s, Local LLM (Qwen3 4B) 0.62 reviews/s, Frontier LLM (Claude Sonnet 5.5) 1.92 reviews/s.
- Specialized ML processed reviews 166x faster than Local LLM (Qwen3 4B) (median of repeated warm trials).
- Specialized ML processed reviews 54x faster than Frontier LLM (Claude Sonnet 5.5) (median of repeated warm trials).
- Claude API cost measured from billed tokens: $1.01 per 1,000 reviews (projected $101 per 100,000).
- Specialized ML estimated electricity: $0.0001 per 1,000 reviews (assumes 120 W at $0.17/kWh).
- Local LLM (Qwen3 4B) estimated electricity: $0.0091 per 1,000 reviews (assumes 120 W at $0.17/kWh).
- Balanced hybrid (simulated from saved predictions): Specialized ML labels every review and sends the least confident 41% to Claude; this matched Claude's 100% accuracy on the labeled reviews for about $0.42 per 1,000 reviews (Claude alone: $1.01). The share sent to Claude is a dial: lower it to spend less, raise it for more accuracy.
- Pairwise sentiment agreement across all analyzed reviews: A vs B 82%, A vs C 84%, B vs C 87% (agreement, not accuracy).
- Hypotheses: H1: Supported; H2: Supported; H3: Supported; H4: Supported for the frontier LLM; H5: Inconclusive (depends on the use case).

Charts: `outputs/charts/`. Full analysis: `outputs/reports/EXPERIMENT_REPORT.md`.
<!-- FINDINGS:END -->

## Quick start with Docker

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/) and about 10 GB free disk.

```bash
git clone https://github.com/benitoperez/ProductLens.git
cd ProductLens
cp .env.example .env        # optional: add ANTHROPIC_API_KEY to enable the Claude pipeline
docker compose up --build
```

Open http://localhost:8501. The first start downloads the local LLM (qwen3:4b, about 2.5 GB) and the specialized
models on first use. The image is CPU-only, so the specialized and local models run slower than on a GPU; uncomment the
`deploy` block in `docker-compose.yml` to give Ollama an NVIDIA GPU. The app is published on `127.0.0.1` only, and Claude
calls stay off until you authorize them in Research Studio, with the $5 spend limit on by default.

## Setup

Requirements: Python 3.11 or 3.12, ~8 GB free disk for models, optional NVIDIA GPU, [Ollama](https://ollama.com/download)
for Pipeline B, an Anthropic API key for Pipeline C (optional).

**Windows (PowerShell)**
```powershell
winget install -e --id Python.Python.3.12
winget install -e --id Ollama.Ollama
cd ProductLens
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu126   # NVIDIA GPU; omit for CPU-only
pip install -r requirements.txt
python scripts\setup.py          # verifies deps, downloads HF models, pulls qwen3:4b
```

**macOS (zsh)**
```bash
brew install python@3.12 ollama && brew services start ollama
cd ProductLens
python3.12 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip && pip install -r requirements.txt   # PyTorch uses Apple MPS automatically
python scripts/setup.py
```

**Models.** Hugging Face models are public and ungated: they download automatically to the standard cache
(`~/.cache/huggingface`) on first use, no account needed. The local LLM: `ollama pull qwen3:4b`.

**Environment variables.** Copy `.env.example` to `.env` (never committed):
```
ANTHROPIC_API_KEY=sk-ant-...
PRODUCTLENS_CLAUDE_MODEL=claude-sonnet-5-5
PRODUCTLENS_OLLAMA_MODEL=qwen3:4b
PRODUCTLENS_API_SPEND_LIMIT=5.00
```
The key can also be entered per session in Research Studio (kept in memory only).

## Run

```bash
python scripts/collect_reviews.py                 # only if data/processed/experiment_dataset.csv is missing
streamlit run app.py                              # the app (works without any API key)
```

## Benchmarks

```bash
python scripts/run_benchmark.py --mode quick --pipelines A B                 # 30 reviews, 1 trial, smoke test
python scripts/run_benchmark.py --mode full --pipelines A B                  # 100/300/900 reviews, 5 trials
python scripts/run_benchmark.py --estimate --mode full --pipelines C         # hosted cost estimate only
python scripts/run_benchmark.py --mode full --pipelines C --authorize-hosted --spend-limit 5
python scripts/generate_report.py                                            # charts + reports, no inference
```
Runs are logged to `outputs/benchmarks/benchmark_runs.jsonl`; interrupted benchmarks resume automatically. A GPU
cool-down guard pauses between runs on hot laptops. Hosted calls stop when the spend guard would be exceeded and the
remaining trials are reported as uncompleted.

## Human labeling

Open **Feedback Explorer → Human labeling mode**. Label each of the 30 reviews positive / neutral / negative from the
text alone (guidelines are on screen). Labels save on every click and you can stop and resume. Then run
`python scripts/generate_report.py` (or open the Benchmark Lab) to compute accuracy, CIs and significance from stored
predictions. No model is re-run.

## Tests

```bash
python -m pytest tests -q                                         # 38 deterministic tests, external services mocked
PRODUCTLENS_LIVE_TESTS=1 python -m pytest tests/test_live.py -v   # real Google Play, HF models, Ollama
PRODUCTLENS_LIVE_TESTS=1 PRODUCTLENS_LIVE_HOSTED=1 python -m pytest tests/test_live.py -v   # + one Claude call (<$0.01)
python tests/ui/smoke_app.py                                      # headless render of every app tab
```

## Scope

- A focused exploratory study. Accuracy is benchmarked against 30 reviews hand-labeled blind, stratified across apps
  and star ratings; app-level breakdowns are descriptive.
- The most recent public Google Play reviews for three unrelated apps (the Apple App Store feed returned no data).
- Timings come from one consumer laptop GPU (RTX 3070 Laptop); Claude timings include real network time.
- Local electricity cost is estimated from typical power draw; the score weights are transparent, adjustable heuristics.
- Themes are compared side by side rather than scored, so usefulness depends on the product team's needs.
- The hybrid routing result is simulated from saved predictions; its cut-off was tuned on the same 30 labeled reviews.

## Future development

Multi-annotator evaluation, validating the hybrid confidence cut-off on fresh labels, a review-domain fine-tuned classifier, the Message
Batches API for cheaper hosted runs, scheduled monitoring of opportunity scores, more review sources.

## Repository layout

```
app.py                 Streamlit app
src/                   config, data processing, sources/, models/, pipelines, statistics, evaluation, reporting, ui/
prompts/               shared LLM prompts (sentiment, themes, consolidation, opportunity briefs)
scripts/               setup, collect_reviews, run_benchmark, generate_report
data/                  raw pool, frozen experiment dataset, human-label sample and labels
outputs/               benchmark runs, predictions, charts, reports, screenshots
tests/                 unit tests (mocked) + opt-in live tests + UI smoke test
```
