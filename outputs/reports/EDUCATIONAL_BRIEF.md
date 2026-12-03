# ProductLens Educational Brief: AI Architecture for Product Managers

_Written for an aspiring AI product manager. Uses this project's own measurements where they exist._

## 1. AI, machine learning and language models
**Artificial intelligence** is the broad goal of software doing tasks that normally need human judgment. **Machine
learning** is the main way we get there today: instead of writing rules, we show a model many examples and it learns
statistical patterns. A **language model** is a machine learning model trained on huge amounts of text so that it can
represent or generate language.

## 2. Specialized models vs general-purpose LLMs
A **specialized model** is trained (or fine-tuned) for one job, such as "positive / neutral / negative". It is small,
fast and predictable, but it can only do that job. A **general-purpose LLM** (Qwen3 4B, Claude) can be instructed in
plain English to do many jobs, including classification and theme discovery, but it is larger, slower and costs more per
item. In ProductLens the same two jobs were given to both kinds of system so the trade-off could be measured.

## 3. How RoBERTa classifies sentiment
`twitter-roberta-base-sentiment-latest` is an **encoder**: it reads the whole review at once and turns it into a vector
(a list of numbers). A small **classification head** on top maps that vector to three scores, one per label, and a
softmax turns them into values that sum to 1. The highest wins. It never writes text. Its score is a "how strongly the
model leans this way" signal, not a calibrated probability that it is right. It was trained on tweets, so app-review
language (for example "the paywall is a scam") is slightly out of its home domain.

## 4. Semantic meaning and embeddings
**Semantic meaning** is what text is about, independent of exact wording: "can't log in" and "sign-in keeps failing" mean
nearly the same thing. An **embedding** is a vector that places text in a space where similar meanings land close
together. Closeness is measured with cosine similarity.

## 5. Qwen3-Embedding conceptually
Qwen3-Embedding-0.6B is a 0.6-billion-parameter model trained so that related texts get nearby vectors. It is
**instruction-aware**: we prefix each review with "Identify the main topic or customer problem discussed in this app
review", nudging the vectors to reflect topic rather than tone. It produces numbers only. It does not label sentiment or
recommend anything.

## 6. How HDBSCAN groups feedback
HDBSCAN is a clustering **algorithm**, not a language model. It looks for dense regions where many embeddings sit close
together and calls each region a cluster; points in sparse areas are labeled **outliers** rather than forced into a
group. We first compress the vectors with PCA (a linear projection to 15 dimensions) because density is hard to judge in
1,024 dimensions. Then TF-IDF picks words that are frequent in one cluster but rare in others to describe it, and the
reviews closest to the cluster center become representative quotes.

## 7. How generative LLMs do the same tasks differently
An LLM reads instructions plus a batch of reviews and **generates** an answer token by token. For sentiment it writes a
label per review; for themes it invents names and descriptions, then assigns each review. We force the answer into a
JSON schema and validate every id and label, because generated text can be malformed or invent things. Batches are
needed because the model's context window is finite, so a second "consolidation" call merges themes found in different
batches.

## 8. Inference vs training vs fine-tuning
**Training** creates a model from scratch (enormously expensive). **Fine-tuning** adapts an existing model to a task with
extra labeled data (what Cardiff NLP did to make RoBERTa a sentiment model). **Inference** is simply using a trained
model to make predictions. ProductLens only does inference: no model was trained or fine-tuned here.

## 9. Parameters and quantization
**Parameters** are the learned numbers inside a model: roughly 125 million for RoBERTa-base, 0.6 billion for the
embedding model, 4 billion for Qwen3 4B and far more for Claude (undisclosed). More parameters usually means more
capability and more compute. **Quantization** stores parameters with fewer bits (Q4_K_M is about 4 bits instead of 16) so
a model fits in less memory and runs faster, at a small quality cost. That is why a 4B model fits on an 8 GB laptop GPU.

## 10. Local vs hosted inference
Local inference (Pipelines A and B) keeps data on the machine and has no per-token bill, but you own the hardware, its
limits and its heat: this experiment's laptop shut down once mid-benchmark and needed cool-down pauses. Hosted inference
(Pipeline C) rents a much larger model per token, adds network latency and sends data to a provider, but needs no local
GPU.

## 11. Model loading vs inference latency
Before a model can answer, its weights must be read from disk into memory: **loading**. That is a one-time cost per
process (measured here: 13.0 s for Pipeline A,
0.4 s for Qwen3 via Ollama). **Inference latency** is the time per
request once loaded. We report them separately because a server pays loading once and inference forever.

## 12. Token-based API pricing
LLM APIs charge per **token** (a word piece, about 4 characters of English). Claude Sonnet 5.5 costs $2 per million input
tokens and $10 per million output tokens (verified 2026-12-03). Cost per review = (input tokens x input price +
output tokens x output price) / reviews. We used the token counts the API actually reported, then extrapolated linearly
for 10,000 and 100,000 reviews and labeled those as projections.

## 13. Measuring throughput and resources
Throughput = reviews successfully processed / seconds of processing. We used Python's `perf_counter`, synchronized the
GPU before stopping the clock, and repeated each measurement. Memory comes from psutil (including Ollama's separate
processes) and nvidia-smi.

## 14. The seven statistical principles in this experiment
1. **Stratified random sampling:** the 30 human-labeled reviews were drawn with a fixed seed, 10 per app, spread across
star bands so all kinds of feedback appear.
2. **Independent ground truth:** you labeled them blind, with no model outputs or star ratings shown.
3. **Controlled variables:** identical reviews, label definitions, prompts, schema and scoring for every pipeline.
4. **Repeated trials:** each timing was repeated, because one run can be unlucky.
5. **Confidence intervals:** a range of plausible true accuracies given only 30 examples.
6. **Statistical significance:** McNemar's test asks whether two models' disagreements lean one way more than chance
would explain.
7. **Effect size:** how big a difference is, and whether it matters for the product.

## 15. Accuracy, macro F1, confidence intervals and McNemar
**Accuracy** is the share of correct labels. **Macro F1** averages, across the three classes, the balance between
precision (when the model says negative, how often is it right) and recall (of the truly negative reviews, how many did
it catch), so a model that ignores the rare neutral class is penalized. A **95% Wilson interval** gives a plausible range
for accuracy; with 30 reviews it is wide (about +/- 15 points). **McNemar's exact test** only looks at reviews where one
model was right and the other wrong; if those split roughly evenly, the difference could be chance. We corrected for
running three comparisons (Holm).

## 16. Why agreement is not accuracy
Two models agreeing on 90% of reviews tells you they behave alike, not that they are right; they can share the same
blind spot. Only comparison with independent human labels measures correctness.

## 17. Statistical vs practical significance
A difference can be statistically real but too small to matter, or large but not yet provable with 30 labels. Product
decisions should weigh the size of the gain against latency, cost and privacy.

## 18. What the measurements showed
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

## 19. When to choose what
- **Specialized models:** high volume, real time, predictable cost, offline or private data, well-defined labels.
- **Local LLMs:** privacy plus flexible instructions, batch workloads, when a capable GPU is available.
- **Hosted frontier LLMs:** nuanced interpretation, naming and summarizing, low volume or high value per item.
- **Hybrid:** most real products: cheap models for every item, a frontier model for the few steps where judgment matters.

## 20. A mental framework for AI product decisions
Ask five questions in order: (1) **What decision** will this output change? (2) **How good is good enough**, measured
against independent labels, not vibes? (3) **What volume and latency** does the experience need? (4) **What does each item
cost** at 10x and 100x scale? (5) **Where can a cheaper model do the job** and the expensive one only do the hard part?
Measure, do not assume. In this project's own hypotheses, several intuitive beliefs needed evidence before they could be
called true.
