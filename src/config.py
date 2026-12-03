"""Central configuration: paths, apps, models, pricing, defaults.

Everything that a reader of the experiment report needs to reproduce a run lives here
or is written into each benchmark record.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except Exception:  # dotenv is optional
    pass

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW_DIR = DATA / "raw"
PROCESSED_DIR = DATA / "processed"
EVAL_DIR = DATA / "evaluation"
SYNTHETIC_DIR = DATA / "synthetic"
OUTPUTS = ROOT / "outputs"
BENCH_DIR = OUTPUTS / "benchmarks"
CHART_DIR = OUTPUTS / "charts"
REPORT_DIR = OUTPUTS / "reports"
PROMPT_DIR = ROOT / "prompts"

for _d in (RAW_DIR, PROCESSED_DIR, EVAL_DIR, SYNTHETIC_DIR, BENCH_DIR, CHART_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

EXPERIMENT_DATASET = PROCESSED_DIR / "experiment_dataset.csv"
EXPERIMENT_MANIFEST = PROCESSED_DIR / "experiment_manifest.json"
HUMAN_SAMPLE = EVAL_DIR / "human_label_sample.csv"
HUMAN_LABELS = EVAL_DIR / "human_labels.json"
PREDICTIONS_DIR = BENCH_DIR / "predictions"
THEMES_DIR = BENCH_DIR / "themes"
RUNS_FILE = BENCH_DIR / "benchmark_runs.jsonl"
for _d in (PREDICTIONS_DIR, THEMES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 20261203
SENTIMENT_LABELS = ("positive", "neutral", "negative")


@dataclass(frozen=True)
class AppSpec:
    product_id: str
    product_name: str
    product_category: str
    google_play_id: str
    app_store_id: str
    target_reviews: int = 300


# Identifiers verified 2026-12-03 (App Store via iTunes Search API; Google Play via store lookup).
APPS: tuple[AppSpec, ...] = (
    AppSpec("cal_ai", "Cal AI", "Health and fitness", "com.viraldevelopment.calai", "6480417616"),
    AppSpec("snapchat", "Snapchat", "Social media", "com.snapchat.android", "447188370"),
    AppSpec("espn_fantasy", "ESPN Fantasy", "Fantasy sports", "com.espn.fantasy.lm.football", "555376968"),
)
APP_BY_ID = {a.product_id: a for a in APPS}

# ---- Models -----------------------------------------------------------------
SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
OLLAMA_MODEL = os.getenv("PRODUCTLENS_OLLAMA_MODEL", "qwen3:4b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
CLAUDE_MODEL = os.getenv("PRODUCTLENS_CLAUDE_MODEL", "claude-sonnet-5-5")

PIPELINES = {
    "A": "Specialized ML (RoBERTa + Qwen3-Embedding + HDBSCAN)",
    "B": "Local LLM (Qwen3 4B via Ollama)",
    "C": "Frontier LLM (Claude Sonnet 5.5)",
}
PIPELINE_SHORT = {"A": "Specialized ML", "B": "Local LLM", "C": "Frontier LLM"}
PIPELINE_COLORS = {"A": "#38BDF8", "B": "#A78BFA", "C": "#F59E0B", "human": "#34D399"}

# ---- Hosted pricing (USD per 1M tokens), verified 2026-12-03 ------------------
PRICING_DATE = "2026-12-03"
CLAUDE_PRICING = {
    "claude-sonnet-5-5": {"input": 2.00, "output": 10.00, "cache_read": 0.10, "cache_write": 2.50},
    "claude-sonnet-5": {"input": 2.00, "output": 10.00, "cache_read": 0.20, "cache_write": 2.50},
    "claude-opus-5-5": {"input": 4.00, "output": 20.00, "cache_read": 0.20, "cache_write": 5.00},
    "claude-haiku-5-5": {"input": 0.10, "output": 0.50, "cache_read": 0.01, "cache_write": 0.125},
}
API_SPEND_LIMIT = float(os.getenv("PRODUCTLENS_API_SPEND_LIMIT", "5.00"))

# ---- Opportunity scoring -------------------------------------------------------
# Heuristic default weights. NOT empirically validated coefficients.
DEFAULT_WEIGHTS = {"frequency": 0.50, "negativity": 0.35, "recency": 0.15}
SENSITIVITY_SCENARIOS = {
    "Baseline": {"frequency": 0.50, "negativity": 0.35, "recency": 0.15},
    "Demand-driven": {"frequency": 0.70, "negativity": 0.20, "recency": 0.10},
    "Dissatisfaction-driven": {"frequency": 0.25, "negativity": 0.60, "recency": 0.15},
    "Emerging-issue-driven": {"frequency": 0.30, "negativity": 0.30, "recency": 0.40},
    "Equal-weight": {"frequency": 1 / 3, "negativity": 1 / 3, "recency": 1 / 3},
}

# ---- Local compute cost assumptions (user-configurable, NOT measured) ---------
DEFAULT_POWER_WATTS = 120.0  # assumed average laptop draw under load
DEFAULT_ELECTRICITY_USD_PER_KWH = 0.17  # assumed US residential average


@dataclass
class BenchmarkConfig:
    name: str
    sample_sizes: tuple[int, ...]
    trials: int
    pipelines: tuple[str, ...] = ("A", "B", "C")
    spend_limit_usd: float = API_SPEND_LIMIT
    sentiment_batch_size: int = 20
    theme_batch_size: int = 40
    seed: int = RANDOM_SEED
    extra: dict = field(default_factory=dict)


QUICK_CONFIG = BenchmarkConfig(name="quick", sample_sizes=(30,), trials=1, spend_limit_usd=0.50)
FULL_CONFIG = BenchmarkConfig(name="full", sample_sizes=(100, 300, 900), trials=5)
