# ProductLens: Case Study

**Role:** product manager, ML engineer and designer (solo). **Stack:** Python, Streamlit, Hugging Face, PyTorch,
Ollama, Anthropic API, HDBSCAN, statsmodels.

## Problem
Small teams sit on thousands of public reviews but have no research team to turn them into priorities. Sentiment
dashboards say how customers feel, not what to build next, and AI tools rarely show their evidence.

## Product opportunity
An evidence-first feedback intelligence tool for founders and PMs: collect external reviews, find recurring problems,
rank them transparently, and link every opportunity to the reviews behind it.

## Solution
A local-first Streamlit app with five areas: Research Studio (collection, uploads, model status), Overview, Feedback
Explorer (with a blind human-labeling mode), Product Opportunities (deterministic Opportunity Signal Score with
sensitivity analysis across five weighting scenarios), and an AI Benchmark Lab.

## Technical architecture
Three interchangeable pipelines run the same two tasks on the same 900 Google Play reviews (Cal AI,
Snapchat, ESPN Fantasy): (A) RoBERTa sentiment + Qwen3 embeddings + HDBSCAN; (B) Qwen3 4B locally through Ollama; (C)
Claude Sonnet 5.5 via API. LLM output is schema-constrained and validated; feedback text is treated as untrusted input;
a spend guard caps hosted cost; every run logs timing, tokens, memory and hardware for reproducibility.

## Experimental design
Five pre-stated hypotheses; seeded stratified sampling; 0 blind single-annotator human labels; repeated warm
timing trials at 100/300/900 reviews; Wilson CIs, exact McNemar with Holm correction, paired bootstrap; effect sizes
judged for practical significance.

## Key measured findings
- Median end-to-end throughput at n=100: Specialized ML 31.84 reviews/s, Local LLM (Qwen3 4B) 0.77 reviews/s.
- Specialized ML processed reviews 41x faster than Local LLM (Qwen3 4B) (median of repeated warm trials).
- Specialized ML estimated electricity: $0.0002 per 1,000 reviews (assumes 120 W at $0.17/kWh).
- Local LLM (Qwen3 4B) estimated electricity: $0.0074 per 1,000 reviews (assumes 120 W at $0.17/kWh).

## Product and engineering trade-offs
- Priority scoring stays deterministic and auditable; LLMs propose and explain, code ranks.
- Specialized models make continuous, real-time analysis cheap; frontier LLMs are reserved for interpretation.
- Local inference protects data but brings hardware limits (this laptop needed thermal cool-downs mid-benchmark).

## Limitations
Exploratory; 0 single-annotator labels limit statistical power; public reviews are a biased sample; timings are
hardware-specific; theme quality lacks an independent reference.

## Future opportunities
Multi-annotator evaluation, confidence-based routing between models, fine-tuning a small review-domain classifier, and
scheduled monitoring of opportunity scores over time.
