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
Five pre-stated hypotheses; seeded stratified sampling; 30 blind single-annotator human labels; repeated warm
timing trials at 100/300/900 reviews; Wilson CIs, exact McNemar with Holm correction, paired bootstrap; effect sizes
judged for practical significance.

## Key measured findings
- Sentiment accuracy on 30 independently human-labeled reviews: Frontier LLM (Claude Sonnet 5.5) 100% (95% CI 89% to 100%), Specialized ML 83% (95% CI 66% to 93%), Local LLM (Qwen3 4B) 77% (95% CI 59% to 88%).
- Statistically significant pairwise differences after Holm correction: B vs C.
- Median end-to-end throughput at n=900: Specialized ML 103.30 reviews/s, Local LLM (Qwen3 4B) 0.76 reviews/s, Frontier LLM (Claude Sonnet 5.5) 1.91 reviews/s.
- Specialized ML processed reviews 135x faster than Local LLM (Qwen3 4B) (median of repeated warm trials).
- Specialized ML processed reviews 54x faster than Frontier LLM (Claude Sonnet 5.5) (median of repeated warm trials).
- Claude API cost measured from billed tokens: $1.00 per 1,000 reviews (projected $100 per 100,000).
- Specialized ML estimated electricity: $0.0001 per 1,000 reviews (assumes 120 W at $0.17/kWh).
- Local LLM (Qwen3 4B) estimated electricity: $0.0074 per 1,000 reviews (assumes 120 W at $0.17/kWh).
- Pairwise sentiment agreement across all analyzed reviews: A vs B 82%, A vs C 84%, B vs C 87% (agreement, not accuracy).

## Product and engineering trade-offs
- Priority scoring stays deterministic and auditable; LLMs propose and explain, code ranks.
- Specialized models make continuous, real-time analysis cheap; frontier LLMs are reserved for interpretation.
- Local inference protects data but brings hardware limits (this laptop needed thermal cool-downs mid-benchmark).

## Limitations
Exploratory; 30 single-annotator labels limit statistical power; public reviews are a biased sample; timings are
hardware-specific; theme quality lacks an independent reference.

## Future opportunities
Multi-annotator evaluation, confidence-based routing between models, fine-tuning a small review-domain classifier, and
scheduled monitoring of opportunity scores over time.
