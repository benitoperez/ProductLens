**Do you really need a frontier LLM for every AI product? I built ProductLens to find out.**

ProductLens reads public app reviews, finds the problems customers keep raising, and ranks them so a PM knows what to
investigate first. Every opportunity links back to the actual reviews.

The interesting part was underneath. I ran the same two tasks (sentiment and theme discovery) on the same 900 Google
Play reviews from Cal AI, Snapchat and ESPN Fantasy with three architectures:

1. Specialized models: a RoBERTa sentiment classifier plus embeddings and clustering
2. A small local LLM: Qwen3 4B on my laptop
3. A frontier LLM: Claude Sonnet 5.5 through the API

What I measured:
- Sentiment accuracy vs my own blind labels (n=30): Frontier LLM 100%, Specialized ML 83%, Local LLM 77%
- Which gaps are statistically real at n=30: specialized vs local LLM not yet; specialized vs frontier LLM not yet; local LLM vs frontier LLM yes
- Speed on 900 reviews: Specialized ML 9s, Local LLM 1447s, Frontier LLM 470s
- Frontier API cost: about $1.01 per 1,000 reviews. Local models: no per-token bill, but not free (hardware, power, and in my case a laptop that needed cool-down breaks)
- A balanced mix: let the fast model handle every review and send only the 41% it is least sure about to Claude. That matched Claude's accuracy on my labeled set for about $0.42 per 1,000 reviews instead of $1.01

What it means for product decisions:
- Speed and cost gaps between architectures were far larger than quality gaps, so the expensive model has to earn its
  place on the specific step where judgment matters.
- You do not have to pick one. A fast model for every review plus a frontier model for the unsure ones gives you a
  dial: spend more for accuracy, or less if good enough is fine.
- Keep prioritization deterministic and auditable. LLMs suggest, code ranks, humans validate.

Scope: an exploratory side project. Accuracy is measured against 30 reviews I labeled blind, and timings come from
one laptop GPU. It is a measured data point to build on.

Charts to attach: accuracy with confidence intervals (01_accuracy_ci.png), throughput by pipeline
(03_throughput.png), cost vs workload (06_cost_vs_workload.png), opportunity ranking sensitivity (12_sensitivity.png).

#AIProductManagement #LLM #MachineLearning #ProductManagement
