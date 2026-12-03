# ProductLens Experimental Report

_Generated 2026-12-03 from saved results by `scripts/generate_report.py`. Exploratory research and educational project, not a formal academic study._

## 1. Executive summary

ProductLens turns public app reviews into ranked, evidence-linked product opportunities, and uses that workload to measure the trade-offs between three AI architectures performing identical tasks: a specialized ML stack (RoBERTa sentiment classifier + Qwen3 embeddings + HDBSCAN), a small local LLM (Qwen3 4B via Ollama) and a frontier hosted LLM (Claude Sonnet 5.5).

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


Hypothesis outcomes: H1 Supported; H2 Supported; H3 Supported; H4 Supported for the frontier LLM; H5 Inconclusive (depends on the use case).

## 2. Product context and problem statement

Founders and product managers rarely have a research team to read thousands of reviews. Feedback is fragmented, sentiment is easy to misread, and prioritization defaults to whoever complains loudest. ProductLens collects external feedback, classifies sentiment, discovers recurring themes, and ranks them with a transparent, deterministic Opportunity Signal Score. Every opportunity links back to the reviews that support it.

## 3. Research question

When building an AI-native product, what are the practical trade-offs between specialized machine learning models, small local general-purpose LLMs, and frontier hosted LLMs across analytical quality, latency, cost, scalability, and computational efficiency?

## 4. Experimental hypotheses

- **H1 Sentiment accuracy:** the frontier hosted LLM achieves higher accuracy than the specialized classifier or the small local LLM.
- **H2 Computational efficiency:** the specialized pipeline has higher throughput and lower latency than the generative pipelines.
- **H3 Unit economics:** the specialized pipeline has lower marginal processing cost at scale (under stated hardware/electricity assumptions).
- **H4 Nuanced understanding:** generative LLMs better interpret mixed, ambiguous, sarcastic or context-dependent feedback.
- **H5 Theme usefulness:** generative LLMs discover more specific, coherent or actionable problems than statistical clustering.

None was assumed true; each is classified Supported, Not supported or Inconclusive in section 26. The standard is practical: a hypothesis is Supported when the result points the expected way, the gap is large enough to matter for a product decision (10+ points), and it is statistically significant against at least one alternative.

## 5. Dataset and data collection methodology

- **Source:** Google Play public review listings (google-play-scraper), lang=en, country=us, sort=NEWEST.
- **Selection:** Newest-review pool per app, cleaned and deduplicated; reviews with >= 4 words; seeded simple random sample (seed=20261203) of up to target size.
- **Collected:** 2026-12-03T09:52:29+00:00; dataset hash `fd27bc070b236b59`; 900 reviews analyzed.
- **Apple App Store:** Checked 2026-12-03: HTTP 200 but zero review entries for all three apps; not usable as a source. This is a disclosed source substitution: the plan preferred a consistent source across apps, and Google Play was the one permitted public source that worked for all three.
- **Ethics/terms:** public listings only, no login, no CAPTCHA or rate-limit circumvention, ~1.5 s between pages, bounded retries. Reviewer names and avatars are never stored; emails, phone numbers and URLs inside text are masked. Text is otherwise preserved (punctuation, negation, emoji).
- **Cleaning:** blank and duplicate reviews removed (by source id and by normalized text within app); reviews under four words excluded because they carry no theme information. Short reviews skew positive, so this rule shifts the sentiment mix.

| App | Category | Google Play package | Raw fetched | After cleaning/dedup | Analyzed | Target | Review dates | Ratings 1/2/3/4/5 |
|---|---|---|---|---|---|---|---|---|
| Cal AI | Health and fitness | com.viraldevelopment.calai | 1600 | 1167 | 300 | 300 | 2026-01-07 to 2026-11-26 | 109/31/30/27/103 |
| Snapchat | Social media | com.snapchat.android | 1600 | 1193 | 300 | 300 | 2026-11-26 to 2026-12-02 | 109/15/12/18/146 |
| ESPN Fantasy | Fantasy sports | com.espn.fantasy.lm.football | 1600 | 1468 | 300 | 300 | 2026-09-03 to 2026-11-29 | 161/47/31/21/40 |

## 6. Application selection rationale

Cal AI (health and fitness, AI calorie tracking), Snapchat (social media at massive scale) and ESPN Fantasy (fantasy sports, seasonal usage) are deliberately unrelated, not competitors. They provide three kinds of feedback language (nutrition accuracy and subscriptions; social features and account issues; live-scoring reliability during game days) to test whether model behavior varies by domain. Product opportunities are always computed per app and never mixed.

## 7. Sample sizes and sampling strategy

- Analysis set: 900 reviews (Cal AI 300, Snapchat 300, ESPN Fantasy 300).
- Scalability samples: nested, app-proportional random subsets of 100, 300 and 900 reviews (seed 20261203); every smaller sample is contained in the larger ones and all pipelines see identical records.
- Human reference sample: 30 reviews, 10 per app, stratified by star band (1-2, 3, 4-5 stars; quota 4/3/3) with seed 20261203. The balanced design over-represents 3-star reviews relative to the collected data, so its sentiment mix is not the natural distribution, and accuracy on it is not a population estimate.

## 8. AI model architecture

| Role | Model | Type | Notes |
|---|---|---|---|
| Sentiment (A) | `cardiffnlp/twitter-roberta-base-sentiment-latest` | RoBERTa-base encoder + classification head, fine-tuned on TweetEval | Outputs class scores, not text. Label map verified from config: 0 negative, 1 neutral, 2 positive. Trained on tweets, so domain shift to app reviews is expected. Softmax scores are recorded but are not calibrated probabilities. |
| Embeddings (A) | `Qwen/Qwen3-Embedding-0.6B` | 0.6B-parameter embedding model (Apache-2.0) | Instruction-prompted, L2-normalized, fp16 on GPU. Represents meaning, does not classify or recommend. |
| Clustering (A) | HDBSCAN (algorithm, not a model) | density-based clustering | After PCA to 15 dims; leaf selection; outliers kept as 'unassigned'. TF-IDF (cluster-as-document) keywords + centroid-nearest representative reviews describe each cluster. |
| Local LLM (B) | `qwen3:4b` via Ollama | 4.0B decoder LLM, Q4_K_M GGUF | Thinking disabled (think=false), temperature 0, seed 42, 16k context, JSON-schema constrained output. |
| Frontier LLM (C) | `claude-sonnet-5-5` via Anthropic API | hosted frontier LLM | Thinking off (`between_tools`, no tools), effort low, JSON-schema structured output, prompt caching on the system prompt. Pricing $2/$10 per 1M input/output tokens (verified 2026-12-03). |

| Pipeline | Exact identifier | Quantization |
|---|---|---|
| A · Specialized ML | cardiffnlp/twitter-roberta-base-sentiment-latest + Qwen/Qwen3-Embedding-0.6B + HDBSCAN | none (fp32 classifier, fp16 embeddings on CUDA) |
| B · Local LLM (Qwen3 4B) | qwen3:4b (digest 359d7dd4bcda) | Q4_K_M |
| C · Frontier LLM (Claude Sonnet 5.5) | claude-sonnet-5-5 | n/a (provider-hosted) |

## 9. The three analytical pipelines

```mermaid
flowchart LR
  R[900 reviews, frozen dataset] --> A1[RoBERTa sentiment] --> A2[Qwen3 embeddings] --> A3[PCA + HDBSCAN per app] --> A4[TF-IDF keywords + representatives]
  R --> B1[Qwen3 4B sentiment, batches of 20] --> B2[Qwen3 4B themes, batches of 40 + consolidation]
  R --> C1[Claude sentiment, batches of 20] --> C2[Claude themes, batches of 40 + consolidation]
  A4 --> S[Deterministic Opportunity Signal Score per app]
  B2 --> S
  C2 --> S
```

All three perform the same two tasks (sentiment; one dominant theme or 'unassigned' per review) and feed the same scoring code. Generative pipelines share identical prompts (`prompts/`). Each review is given to the LLMs as escaped text inside `<review>` tags with short per-batch ids (r1..rN) that are mapped back locally, so models cannot invent feedback ids; unknown ids/labels are discarded and counted, skipped ids get one bounded retry, and remaining failures count as incorrect. Theme discovery processes each app separately in batches of 40 reviews (truncated to 500 characters) followed by one consolidation call that merges batch-level themes.

## 10. Technology stack

Python 3.12, Streamlit, Pandas/NumPy, Hugging Face Transformers, PyTorch (CUDA), Sentence Transformers, Ollama, HDBSCAN, scikit-learn, SciPy, Statsmodels, Anthropic Python SDK, httpx, google-play-scraper, Plotly (app), Matplotlib (exported charts), psutil, pytest, CSV/JSON persistence, Git. No database, vector store, agent framework or separate backend.

## 11. Controlled experimental methodology

Controlled: input records and text, sample sizes, task and label definitions, output schema, evaluation code, downstream scoring and random seeds. Not perfectly controllable, and therefore recorded per run: batch sizes (A: 32 for encoders; B/C: 20 for sentiment and 40 for themes), context windows, quantization, devices, decoding settings and the provider's infrastructure. Pipeline A sees full reviews up to 512 tokens; LLMs see reviews up to 1,500 characters for sentiment and 500 for themes.

## 12. The seven statistical principles

1. **Stratified random sampling:** seeded, stratified 30-review human sample (section 7) and seeded nested benchmark samples.
2. **Independent human ground truth:** the user labeled reviews one at a time in a blind interface that hides star ratings and all model outputs. No label was generated, inferred or augmented, and Claude output is never used as ground truth. This is a single-annotator reference, not infallible truth.
3. **Controlled variables:** section 11.
4. **Repeated trials:** warm trials per pipeline and size, with pipeline order rotated each trial; model loading is timed separately; no cached predictions are reused between trials. Five trials were planned at every size; see section 19 for the trials completed.
5. **Confidence intervals:** 95% Wilson intervals for accuracy; paired percentile bootstrap (10,000 resamples, seeded) for accuracy differences.
6. **Statistical significance:** exact McNemar tests on paired correctness for all three pairs, Holm-corrected, alpha 0.05.
7. **Effect size and practical significance:** percentage-point accuracy gaps, speed multipliers, throughput ratios, cost ratios and memory differences (section 16).

## 13. Human reference labeling methodology

Labels completed: **30/30** (distribution: {'negative': 17, 'positive': 10, 'neutral': 3}). Guidelines (shared verbatim with the LLM prompts): positive = primarily satisfaction; negative = primarily dissatisfaction; neutral = factual, balanced or no dominant sentiment; mixed = dominant sentiment if identifiable, else neutral; feature requests are labeled by expressed sentiment. Labels autosave and can be resumed.

## 14. Sentiment accuracy results

| Pipeline | n | Correct | Accuracy | 95% Wilson CI | Macro F1 | Failed predictions |
|---|---|---|---|---|---|---|
| Specialized ML | 30 | 25 | 83.3% | 66% to 93% | 0.765 | 0 |
| Local LLM (Qwen3 4B) | 30 | 23 | 76.7% | 59% to 88% | 0.582 | 0 |
| Frontier LLM (Claude Sonnet 5.5) | 30 | 30 | 100.0% | 89% to 100% | 1.000 | 0 |

![Accuracy with confidence intervals](../charts/01_accuracy_ci.png)
![Confusion matrices](../charts/08_confusion_matrices.png)

Accuracy and macro F1 count failed or missing predictions as incorrect. Macro F1 averages over the classes present in the reference set.

## 15. Confidence intervals and statistical significance

| Comparison | Paired n | Discordant | First-only correct | Second-only correct | Exact p | Holm-adjusted p | Significant at 0.05 | Accuracy diff (pp) | 95% paired bootstrap CI (pp) |
|---|---|---|---|---|---|---|---|---|---|
| A vs B | 30 | 6 | 4 | 2 | 0.6875 | 0.6875 | no | +6.7 | -10 to +23 |
| A vs C | 30 | 5 | 0 | 5 | 0.0625 | 0.1250 | no | -16.7 | -30 to -3 |
| B vs C | 30 | 7 | 0 | 7 | 0.0156 | 0.0469 | yes | -23.3 | -40 to -10 |


With n = 30, a Wilson interval around 80% accuracy spans roughly 63% to 90%; only large gaps can be detected. A non-significant McNemar result does not show two pipelines are equivalent. Because the reference sample is stratified, these intervals describe this sample, not all reviews of these apps.

## 16. Effect sizes and practical significance

- Accuracy gaps (percentage points): A - B: +6.7, A - C: -16.7, B - C: -23.3

- Speed multipliers at n=100: A faster than B by 69.55x, A faster than C by 30.54x, B faster than C by 0.44x

- Speed multipliers at n=300: A faster than B by 141.14x, A faster than C by 65.02x, B faster than C by 0.46x

- Speed multipliers at n=900: A faster than B by 166.14x, A faster than C by 53.95x, B faster than C by 0.32x

- Cost ratios: C api / A electricity (assumed) = 18374.5x, C api / B electricity (assumed) = 110.9x

- Peak local memory: Specialized ML 3049.3 MB RAM, GPU device peak 7821.0 MB, Local LLM (Qwen3 4B) 3142.7 MB RAM, GPU device peak 7828.0 MB, Frontier LLM (Claude Sonnet 5.5) 696.6 MB RAM, GPU device peak 7823.0 MB


Practical reading: a statistically detectable accuracy edge only matters if it changes decisions. A few points of sentiment accuracy rarely change which theme ranks first, while a 10x or 100x latency or cost gap changes what is feasible to run continuously, so the efficiency gaps carry more product weight than small accuracy differences.

## 17. Model agreement and disagreements

| Pair | n | Agreement | Cohen's kappa |
|---|---|---|---|
| A vs B | 900 | 82% | 0.692 |
| A vs C | 900 | 84% | 0.724 |
| B vs C | 900 | 87% | 0.770 |

All three pipelines gave the same label on 77% of 900 reviews; 207 reviews had at least one disagreement. Agreement is not accuracy: two models can agree and both be wrong.

![Model agreement](../charts/07_model_agreement.png)

| Pipeline | App | positive | neutral | negative |
|---|---|---|---|---|
| Specialized ML | Cal AI | 41% | 12% | 47% |
| Specialized ML | ESPN Fantasy | 17% | 9% | 75% |
| Specialized ML | Snapchat | 41% | 20% | 39% |
| Local LLM (Qwen3 4B) | Cal AI | 34% | 19% | 48% |
| Local LLM (Qwen3 4B) | ESPN Fantasy | 12% | 13% | 75% |
| Local LLM (Qwen3 4B) | Snapchat | 38% | 17% | 45% |
| Frontier LLM (Claude Sonnet 5.5) | Cal AI | 40% | 11% | 49% |
| Frontier LLM (Claude Sonnet 5.5) | ESPN Fantasy | 15% | 8% | 77% |
| Frontier LLM (Claude Sonnet 5.5) | Snapchat | 42% | 14% | 44% |

## 18. Theme discovery comparison

| Pipeline | App | Themes | Coverage | Unassigned | Median theme size | Largest theme share |
|---|---|---|---|---|---|---|
| Specialized ML | cal_ai | 4 | 48% | 52% | 32.5 | 21% |
| Specialized ML | espn_fantasy | 5 | 43% | 57% | 17.0 | 14% |
| Specialized ML | snapchat | 6 | 35% | 65% | 17.5 | 8% |
| Local LLM (Qwen3 4B) | cal_ai | 61 | 100% | 0% | 2.0 | 13% |
| Local LLM (Qwen3 4B) | espn_fantasy | 22 | 100% | 0% | 6.0 | 27% |
| Local LLM (Qwen3 4B) | snapchat | 14 | 98% | 2% | 12.5 | 34% |
| Frontier LLM (Claude Sonnet 5.5) | cal_ai | 12 | 99% | 1% | 18.0 | 21% |
| Frontier LLM (Claude Sonnet 5.5) | espn_fantasy | 13 | 99% | 1% | 12.0 | 26% |
| Frontier LLM (Claude Sonnet 5.5) | snapchat | 13 | 98% | 2% | 14.0 | 28% |

| App | Pair | ARI (all) | NMI (all) | ARI (both assigned) | n both assigned |
|---|---|---|---|---|---|
| cal_ai | A vs B | 0.003 | 0.230 | 0.066 | 145 |
| cal_ai | A vs C | 0.118 | 0.344 | 0.489 | 144 |
| cal_ai | B vs C | 0.103 | 0.452 | 0.105 | 297 |
| espn_fantasy | A vs B | 0.024 | 0.179 | 0.097 | 129 |
| espn_fantasy | A vs C | 0.048 | 0.243 | 0.212 | 128 |
| espn_fantasy | B vs C | 0.242 | 0.438 | 0.240 | 296 |
| snapchat | A vs B | -0.028 | 0.183 | 0.180 | 104 |
| snapchat | A vs C | -0.022 | 0.283 | 0.425 | 104 |
| snapchat | B vs C | 0.295 | 0.418 | 0.305 | 288 |

No independently annotated reference topics exist, so no theme-discovery accuracy is claimed. ARI/NMI measure how similarly two pipelines partition the same reviews (agreement, not correctness). Pipeline A themes are extractive (keywords and representative quotes); generative themes are model-written names and descriptions. Longer or more fluent names are not evidence of better themes.

- Specialized ML example themes: Pay / free trial / money; Used / good / best; Meal / calories / add; Weight / lose / loss

- Local LLM (Qwen3 4B) example themes: Login fails after update; Inconsistent calorie counts; Login fails after update; Macros and calorie goals; Subscription pricing model

- Frontier LLM (Claude Sonnet 5.5) example themes: Paywall & Misleading 'Free' Pricing; Inaccurate AI Food Recognition & Calorie Data; Crashes, Lag & Bugs; Account, Login & Platform Friction; Easy to Use & General Praise

## 19. Latency and repeated timing trials

| pipeline | sample_size | trials | median_s | mean_s | min_s | max_s | std_s | median_throughput | median_latency_per_review_ms | median_cost_usd | model_loading_s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A · Specialized ML | 100 | 5 | 1.788 | 2.414 | 1.436 | 3.937 | 1.074 | 55.914 | 17.89 | 0.0 | 16.37 |
| B · Local LLM | 100 | 5 | 124.35 | 121.692 | 97.159 | 135.355 | 15.097 | 0.804 | 1243.5 | 0.0 | 31.38 |
| C · Frontier LLM | 100 | 5 | 54.597 | 57.317 | 53.291 | 69.464 | 6.824 | 1.832 | 545.97 | 0.09454 | 0.0 |
| A · Specialized ML | 300 | 5 | 2.782 | 2.837 | 2.536 | 3.317 | 0.288 | 107.835 | 9.27 | 0.0 | 43.14 |
| B · Local LLM | 300 | 5 | 392.638 | 477.495 | 357.311 | 858.881 | 214.241 | 0.764 | 1308.79 | 0.0 | 31.38 |
| C · Frontier LLM | 300 | 5 | 180.878 | 183.678 | 178.445 | 190.851 | 5.243 | 1.659 | 602.93 | 0.33704 | 0.0 |
| A · Specialized ML | 900 | 3 | 8.712 | 8.677 | 7.921 | 9.398 | 0.739 | 103.303 | 9.68 | 0.0 | 12.98 |
| B · Local LLM | 900 | 3 | 1447.432 | 1371.391 | 1179.255 | 1487.487 | 167.596 | 0.622 | 1608.26 | 0.0 | 0.44 |
| C · Frontier LLM | 900 | 3 | 470.046 | 468.318 | 460.055 | 474.854 | 7.549 | 1.915 | 522.27 | 0.9095 | 0.0 |

![Repeated trials](../charts/05_trial_distributions.png)
![Accuracy vs latency](../charts/02_accuracy_vs_latency.png)

Boundary: from first input text to validated sentiment labels and theme assignments for all apps; model download and loading are excluded and reported separately (`model_loading_s`). With five or fewer aggregate trials, P95 latency is not reported. Planned design: five trials at each size. To stay within the host laptop's thermal limits (it shut down once mid-run with the GPU idling at 85 C), the 900-review configuration ran three trials and a cool-down pause (GPU below 75 C) preceded each run; temperatures are stored in every run record.

Median stage timings (s):

| pipeline | sample_size | preprocessing | sentiment_inference | embedding | theme_discovery |
|---|---|---|---|---|---|
| A | 100 | 0.0 | 0.64 | 1.086 | 0.105 |
| A | 300 | 0.0 | 1.214 | 1.466 | 0.079 |
| A | 900 | 0.001 | 3.544 | 4.497 | 0.502 |
| B | 100 | 0.0 | 42.223 |  | 79.128 |
| B | 300 | 0.0 | 108.869 |  | 279.263 |
| B | 900 | 0.0 | 296.695 |  | 1091.099 |
| C | 100 | 0.0 | 15.87 |  | 38.901 |
| C | 300 | 0.0 | 45.294 |  | 135.814 |
| C | 900 | 0.0 | 142.832 |  | 323.85 |

## 20. Scalability and throughput

![Time vs sample size](../charts/04_time_vs_size.png)
![Throughput](../charts/03_throughput.png)

Throughput = successfully processed reviews / end-to-end processing time.

## 21. API costs and local compute estimates

Total estimated API spend across all logged runs: **$4.89** (full experiment: $4.89), computed from provider-reported input, output and cache tokens at list prices verified 2026-12-03. Local pipelines incur no per-token charges; their electricity figures use measured duration but ASSUMED power draw and price, and exclude hardware depreciation.

| Pipeline | Basis | Per review | Per 100 | Per 1,000 | Per 10,000 (projected) | Per 100,000 (projected) |
|---|---|---|---|---|---|---|
| Specialized ML | measured time x ASSUMED power x ASSUMED price | $0.000000 | $0.0000 | $0.000 | $0.00 | $0.01 |
| Local LLM (Qwen3 4B) | measured time x ASSUMED power x ASSUMED price | $0.000009 | $0.0009 | $0.009 | $0.09 | $0.91 |
| Frontier LLM (Claude Sonnet 5.5) | measured tokens x list price | $0.001011 | $0.1011 | $1.011 | $10.11 | $101.06 |
![Cost vs workload](../charts/06_cost_vs_workload.png)

## 22. Resource consumption

| pipeline | python_peak_rss_mb | ollama_peak_rss_mb | combined_local_peak_rss_mb | torch_peak_allocated_mb | gpu_device_peak_used_mb | gpu_device_baseline_mb | python_mean_cpu_pct | ollama_mean_cpu_pct | system_mean_cpu_pct |
|---|---|---|---|---|---|---|---|---|---|
| A | 3049.3 |  | 3049.3 | 1931.6 | 7821.0 | 7821.0 | 108.2 |  | 60.1 |
| B | 3036.2 | 106.5 | 3142.7 | 1621.2 | 7828.0 | 7821.0 | 11.2 | 4.3 | 92.0 |
| C | 696.6 |  | 696.6 | 0.0 | 7823.0 | 7821.0 | 11.9 |  | 46.5 |
![Memory](../charts/09_memory.png)

Pipeline B memory includes the separate Ollama server/runner processes. GPU memory is device-wide (includes any other process on the GPU, with the pre-run baseline recorded). Provider-side resources for Claude are unobservable and not estimated.

Reliability:

| pipeline | runs | predictions | failures | calls | failed_calls | retries | invalid_outputs | mean_unassigned | budget_stops | completion_rate |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 13 | 4700 | 0 | 0 | 0 | 0 | 0 | 0.4248717948717949 | 0 | 1.0 |
| B | 13 | 4700 | 0 | 391 | 3 | 9 | 0 | 0.0020512820512820513 | 0 | 1.0 |
| C | 13 | 4700 | 0 | 391 | 0 | 0 | 0 | 0.01 | 0 | 1.0 |

Output consistency across repeated trials (share of reviews with identical sentiment in every trial): Specialized ML: n=100 100.0%, n=300 100.0%, n=900 100.0%; Local LLM (Qwen3 4B): n=100 100.0%, n=300 100.0%, n=900 100.0%; Frontier LLM (Claude Sonnet 5.5): n=100 97.0%, n=300 98.0%, n=900 98.2%

## 23. Overall comparative findings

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

### Hybrid routing: a dial between cost and accuracy

The specialized classifier labels every review and reports how confident it is. Reviews below a confidence cut-off are handed to Claude. This was simulated from the saved predictions of both pipelines (no extra model calls); cost and time scale with the share of reviews escalated.

| Confidence cut-off | Sent to Claude | Accuracy (labeled) | Cost per 1,000 | Reviews/s |
|---|---|---|---|---|
| none (specialized only) | 0% | 25/30 (83%) | $0.0001 | 103.3 |
| < 0.50 | 3% | 25/30 (83%) | $0.03 | 40.4 |
| < 0.60 | 11% | 25/30 (83%) | $0.11 | 15.0 |
| < 0.70 | 20% | 26/30 (87%) | $0.20 | 8.8 |
| < 0.75 | 25% | 28/30 (93%) | $0.25 | 7.2 |
| < 0.80 | 32% | 28/30 (93%) | $0.32 | 5.7 |
| < 0.85 | 41% | 30/30 (100%) | $0.42 | 4.4 |
| < 0.90 | 55% | 30/30 (100%) | $0.56 | 3.4 |
| < 0.95 | 78% | 30/30 (100%) | $0.79 | 2.4 |
| all reviews (Claude only) | 100% | 30/30 (100%) | $1.01 | 1.9 |

A balanced setting: escalating the least confident 41% matched Claude's 100% accuracy on the labeled reviews for about $0.42 per 1,000 reviews, versus $1.01 for Claude alone, at roughly 2.4x the speed. It is not the only right answer: a team that is comfortable with slightly lower accuracy can escalate fewer reviews and spend less. The cut-off was tuned on the same 30 labeled reviews, so the next step is confirming it on a fresh labeled set. Sending the unsure reviews to the local LLM instead peaked at 83%, so the local model did not add accuracy on top of the specialized classifier.

## 24. Secondary application-specific findings

| App | Pipeline | n | Accuracy | 95% CI |
|---|---|---|---|---|
| Cal AI | Specialized ML | 10 | 90% | 60% to 98% |
| Cal AI | Local LLM (Qwen3 4B) | 10 | 70% | 40% to 89% |
| Cal AI | Frontier LLM (Claude Sonnet 5.5) | 10 | 100% | 72% to 100% |
| ESPN Fantasy | Specialized ML | 10 | 90% | 60% to 98% |
| ESPN Fantasy | Local LLM (Qwen3 4B) | 10 | 90% | 60% to 98% |
| ESPN Fantasy | Frontier LLM (Claude Sonnet 5.5) | 10 | 100% | 72% to 100% |
| Snapchat | Specialized ML | 10 | 70% | 40% to 89% |
| Snapchat | Local LLM (Qwen3 4B) | 10 | 70% | 40% to 89% |
| Snapchat | Frontier LLM (Claude Sonnet 5.5) | 10 | 100% | 72% to 100% |

![App breakdown](../charts/10_app_breakdown.png)
Each app has about 10 human labels; these breakdowns are descriptive only and support no app-specific accuracy claims.

## 25. Product opportunity findings for each application

Weights 50/35/15 (frequency/negativity/recency) are **heuristic assumptions, not empirically validated coefficients**. Frequency = theme share relative to the app's largest theme; negativity = share of the theme's reviews labeled negative by the same pipeline; recency = share of the theme's reviews in the app's newest date quartile (0.25 = no trend). Sensitivity scenarios: baseline 50/35/15, demand-driven 70/20/10, dissatisfaction-driven 25/60/15, emerging-issue-driven 30/30/40, equal-weight. Ranking stability indicates robustness to weighting assumptions, not proof of business impact. Public review prevalence is not representative of the full customer base, and this score is not RICE.

### Frontier LLM (Claude Sonnet 5.5)

**Cal AI** (unassigned/outlier share 1%)

| rank | theme_name | score | n_reviews | share | negativity | recency |
|---|---|---|---|---|---|---|
| 1 | Paywall & Misleading 'Free' Pricing | 70.3 | 39 | 13.0% | 92% | 0.44 |
| 2 | Inaccurate AI Food Recognition & Calorie Data | 65.2 | 32 | 10.7% | 94% | 0.44 |
| 3 | Crashes, Lag & Bugs | 63.8 | 38 | 12.7% | 79% | 0.37 |
| 4 | Account, Login & Platform Friction | 51.3 | 16 | 5.3% | 94% | 0.38 |
| 5 | Easy to Use & General Praise | 50.7 | 62 | 20.7% | 0% | 0.05 |

Sensitivity: mean rank range 3.17 (max 9); top-3 under all five scenarios: Paywall & Misleading 'Free' Pricing. Spearman correlation with baseline ranking: Demand-driven: rho 0.825; Dissatisfaction-driven: rho 0.832; Emerging-issue-driven: rho 0.832; Equal-weight: rho 0.874.

**ESPN Fantasy** (unassigned/outlier share 1%)

| rank | theme_name | score | n_reviews | share | negativity | recency |
|---|---|---|---|---|---|---|
| 1 | App won't open or stuck loading | 86.9 | 78 | 26.0% | 96% | 0.22 |
| 2 | Crashes, glitches and slow performance | 58.4 | 36 | 12.0% | 89% | 0.28 |
| 3 | Confusing UI, layout and navigation | 55.2 | 30 | 10.0% | 90% | 0.30 |
| 4 | Missing or removed fantasy features | 53.6 | 32 | 10.7% | 81% | 0.31 |
| 5 | Worse than old NFL Fantasy app after merger | 53.0 | 23 | 7.7% | 100% | 0.22 |

Sensitivity: mean rank range 2.31 (max 6); top-3 under all five scenarios: App won't open or stuck loading, Crashes, glitches and slow performance. Spearman correlation with baseline ranking: Demand-driven: rho 0.863; Dissatisfaction-driven: rho 0.912; Emerging-issue-driven: rho 0.967; Equal-weight: rho 0.978.

**Snapchat** (unassigned/outlier share 2%)

| rank | theme_name | score | n_reviews | share | negativity | recency |
|---|---|---|---|---|---|---|
| 1 | General praise | 54.4 | 84 | 28.0% | 1% | 0.26 |
| 2 | Install, download and app not working | 51.6 | 29 | 9.7% | 86% | 0.28 |
| 3 | Account bans, locks and access problems | 50.4 | 20 | 6.7% | 95% | 0.35 |
| 4 | Unwanted and re-enabled notifications | 48.7 | 19 | 6.3% | 100% | 0.16 |
| 5 | Intrusive ads, paid features and AI content | 45.1 | 12 | 4.0% | 83% | 0.58 |

Note: 'General praise' (1% negative) reaches the baseline top 3 mostly on volume. It is praise or neutral discussion, not a problem to fix; the dissatisfaction-driven scenario demotes it. This is a known weakness of frequency-heavy weights and a reason to read the sensitivity table.

Sensitivity: mean rank range 4.38 (max 10); top-3 under all five scenarios: none. Spearman correlation with baseline ranking: Demand-driven: rho 0.764; Dissatisfaction-driven: rho 0.577; Emerging-issue-driven: rho 0.824; Equal-weight: rho 0.835.

### Local LLM (Qwen3 4B)

**Cal AI** (unassigned/outlier share 0%)

| rank | theme_name | score | n_reviews | share | negativity | recency |
|---|---|---|---|---|---|---|
| 1 | Login fails after update | 69.6 | 40 | 13.3% | 48% | 0.20 |
| 2 | Inconsistent calorie counts | 52.5 | 2 | 0.7% | 100% | 1.00 |
| 3 | Login fails after update | 52.5 | 2 | 0.7% | 100% | 1.00 |
| 4 | Macros and calorie goals | 52.5 | 2 | 0.7% | 100% | 1.00 |
| 5 | Subscription pricing model | 51.5 | 10 | 3.3% | 90% | 0.50 |

Sensitivity: mean rank range 17.61 (max 53); top-3 under all five scenarios: none. Spearman correlation with baseline ranking: Demand-driven: rho 0.648; Dissatisfaction-driven: rho 0.891; Emerging-issue-driven: rho 0.852; Equal-weight: rho 0.89.

**ESPN Fantasy** (unassigned/outlier share 0%)

| rank | theme_name | score | n_reviews | share | negativity | recency |
|---|---|---|---|---|---|---|
| 1 | App crashes and instability | 86.6 | 80 | 26.7% | 94% | 0.25 |
| 2 | Performance and loading speed problems | 63.5 | 44 | 14.7% | 93% | 0.23 |
| 3 | UI navigation and layout issues | 62.4 | 52 | 17.3% | 73% | 0.29 |
| 4 | Feature removals and changes | 51.9 | 3 | 1.0% | 100% | 1.00 |
| 5 | Missing essential features | 45.2 | 20 | 6.7% | 85% | 0.20 |

Sensitivity: mean rank range 4.41 (max 10); top-3 under all five scenarios: App crashes and instability, Performance and loading speed problems. Spearman correlation with baseline ranking: Demand-driven: rho 0.962; Dissatisfaction-driven: rho 0.886; Emerging-issue-driven: rho 0.899; Equal-weight: rho 0.971.

**Snapchat** (unassigned/outlier share 2%)

| rank | theme_name | score | n_reviews | share | negativity | recency |
|---|---|---|---|---|---|---|
| 1 | User experience and interface problems | 57.3 | 103 | 34.3% | 10% | 0.26 |
| 2 | Lock screen and notification management | 50.5 | 1 | 0.3% | 100% | 1.00 |
| 3 | App crashes and stability issues | 48.5 | 52 | 17.3% | 56% | 0.25 |
| 4 | Ad and promotional content issues | 48.0 | 15 | 5.0% | 93% | 0.53 |
| 5 | AI features and moderation problems | 41.5 | 3 | 1.0% | 100% | 0.33 |

Note: 'User experience and interface problems' (10% negative) reaches the baseline top 3 mostly on volume. It is praise or neutral discussion, not a problem to fix; the dissatisfaction-driven scenario demotes it. This is a known weakness of frequency-heavy weights and a reason to read the sensitivity table.

Sensitivity: mean rank range 4.0 (max 11); top-3 under all five scenarios: none. Spearman correlation with baseline ranking: Demand-driven: rho 0.899; Dissatisfaction-driven: rho 0.6; Emerging-issue-driven: rho 0.916; Equal-weight: rho 0.943.

### Specialized ML

**Cal AI** (unassigned/outlier share 52%)

| rank | theme_name | score | n_reviews | share | negativity | recency |
|---|---|---|---|---|---|---|
| 1 | Pay / free trial / money | 54.3 | 30 | 10.0% | 67% | 0.50 |
| 2 | Used / good / best | 51.0 | 64 | 21.3% | 2% | 0.03 |
| 3 | Meal / calories / add | 49.7 | 16 | 5.3% | 88% | 0.44 |
| 4 | Weight / lose / loss | 30.6 | 35 | 11.7% | 6% | 0.09 |

Note: 'Used / good / best' (2% negative) reaches the baseline top 3 mostly on volume. It is praise or neutral discussion, not a problem to fix; the dissatisfaction-driven scenario demotes it. This is a known weakness of frequency-heavy weights and a reason to read the sensitivity table.

Sensitivity: mean rank range 1.75 (max 3); top-3 under all five scenarios: Pay / free trial / money, Used / good / best. Spearman correlation with baseline ranking: Demand-driven: rho 0.6; Dissatisfaction-driven: rho 0.4; Emerging-issue-driven: rho 0.8; Equal-weight: rho 0.8.

**ESPN Fantasy** (unassigned/outlier share 57%)

| rank | theme_name | score | n_reviews | share | negativity | recency |
|---|---|---|---|---|---|---|
| 1 | Fantasy / nfl / espn | 77.5 | 42 | 14.0% | 71% | 0.17 |
| 2 | Far / old / basic | 76.0 | 42 | 14.0% | 62% | 0.29 |
| 3 | Load / work / won't | 59.6 | 17 | 5.7% | 100% | 0.29 |
| 4 | Won't open / refuses open / open half | 54.5 | 15 | 5.0% | 93% | 0.27 |
| 5 | League / team / blocked | 43.2 | 13 | 4.3% | 69% | 0.23 |

Sensitivity: mean rank range 1.4 (max 3); top-3 under all five scenarios: Fantasy / nfl / espn, Load / work / won't. Spearman correlation with baseline ranking: Demand-driven: rho 1.0; Dissatisfaction-driven: rho 0.5; Emerging-issue-driven: rho 0.9; Equal-weight: rho 0.9.

**Snapchat** (unassigned/outlier share 65%)

| rank | theme_name | score | n_reviews | share | negativity | recency |
|---|---|---|---|---|---|---|
| 1 | Download / working / days | 59.8 | 12 | 4.0% | 92% | 0.25 |
| 2 | Notifications / care / snapchat | 58.6 | 12 | 4.0% | 92% | 0.17 |
| 3 | Good good / filters / pictures | 53.6 | 25 | 8.3% | 0% | 0.24 |
| 4 | Application / nice / love | 44.5 | 20 | 6.7% | 0% | 0.30 |
| 5 | Snapchat / password / hai | 42.0 | 16 | 5.3% | 12% | 0.38 |

Note: 'Good good / filters / pictures' (0% negative) reaches the baseline top 3 mostly on volume. It is praise or neutral discussion, not a problem to fix; the dissatisfaction-driven scenario demotes it. This is a known weakness of frequency-heavy weights and a reason to read the sensitivity table.

Sensitivity: mean rank range 3.0 (max 3); top-3 under all five scenarios: none. Spearman correlation with baseline ranking: Demand-driven: rho -0.029; Dissatisfaction-driven: rho 0.829; Emerging-issue-driven: rho 0.943; Equal-weight: rho 0.943.

![Opportunities](../charts/11_opportunities_C.png)
![Sensitivity](../charts/12_sensitivity.png)

## 26. Hypothesis evaluation

| Hypothesis | Status | Basis |
|---|---|---|
| H1 | Supported | Claude was the most accurate (100% vs A 83%, B 77%), a lead of at least 17 points over every alternative, significant against at least one (vs A: Holm p=0.125; vs B: Holm p=0.047). |
| H2 | Supported | A's slowest trial beat the other pipeline's fastest trial in 6/6 size-by-pipeline comparisons (median throughput reported in the timing table). |
| H3 | Supported | A estimated marginal cost $5.50e-08/review (assumed 120.0 W, $0.17/kWh) vs B $9.11e-06/review, C $1.01e-03/review. Local values are estimates from assumed power draw; C is measured token usage x list price. |
| H4 | Supported for the frontier LLM | On the 9 trickiest human-labeled reviews (neutral, mixed, or star rating at odds with the text): A 44%, B 22%, C 100%. The local LLM did not beat the specialized model here. |
| H5 | Inconclusive (depends on the use case) | Claude's themes read clearer and more specific, which helps when a team needs a precise problem statement. The statistical clusters are cheaper and often point to the same product area, which can be enough when the goal is simply knowing where to look. Theme quality was compared side by side rather than scored, so the better choice depends on the business. |


H4 hard-case subset (n=9; human=neutral OR star/label conflict OR pipelines disagree): accuracy Specialized ML 44%, Local LLM (Qwen3 4B) 22%, Frontier LLM (Claude Sonnet 5.5) 100%.

## 27. Product management implications

- The quality spread on this sample was 23 points between the most and least accurate pipelines (Frontier LLM (Claude Sonnet 5.5) vs Local LLM (Qwen3 4B)). Read it next to the confidence intervals before paying for it.
- Specialized models finished 900 reviews in 8.7s, fast enough for real-time dashboards and re-analysis on every filter change; the generative pipelines suit batch or scheduled jobs.
- The frontier model's edge concentrated in hard cases: on 9 ambiguous or rating-conflicting reviews it scored 100% vs 44% for the specialized model. That points to routing: let the fast model handle clear-cut reviews and escalate low-confidence or disputed ones to the frontier model.
- Routing works in practice here: escalating the least confident 41% of reviews to Claude matched Claude's accuracy on the labeled set at about $0.42 per 1,000 reviews instead of $1.01. The escalation share is a budget dial, not a fixed answer.
- Keep scoring deterministic and auditable: LLMs propose themes, code computes priority, humans validate.

## 28. Architecture recommendations by use case

| Use case | Recommended architecture | Why |
|---|---|---|
| High-volume, real-time sentiment tagging | Specialized classifier | Highest throughput, near-zero marginal cost, deterministic, runs offline |
| Privacy-sensitive or offline analysis | Specialized models or local LLM | Data never leaves the device; no per-token cost; slower for generative tasks on laptop hardware |
| Exploratory research, rich theme naming, executive summaries | Frontier LLM | Best language understanding and coherent naming per call; pay per token and network latency |
| Production feedback intelligence | Hybrid: embeddings/clustering + classifier for volume, frontier LLM to interpret top clusters | Most of the speed/cost benefit of specialized models with LLM-quality interpretation where it matters |

## 29. Scope and limitations

- **Scope:** a focused exploratory study. Accuracy is benchmarked against 30 reviews hand-labeled blind by one annotator, stratified across apps and star ratings; app-level breakdowns are descriptive.
- **Data:** the most recent public Google Play reviews for three unrelated apps (the Apple App Store feed returned no data). Public reviews lean toward vocal customers, which suits a tool built to surface complaints.
- **Models:** RoBERTa was trained on tweets rather than app reviews; generative outputs can vary run to run, and repeated-trial consistency is reported.
- **Hardware:** timings come from one consumer laptop GPU (RTX 3070 Laptop) with cool-down pauses between runs; three trials at n=900. Claude timings include real network time, and some Claude runs overlapped with local runs.
- **Costs:** Claude cost is measured from billed tokens; local electricity is estimated from typical power draw. A few cents from one restarted Claude run were billed but not logged.
- **Themes:** compared side by side rather than scored against a reference, so usefulness is left to the reader's product context (H5).

## 30. Opportunities for future research

- Multiple annotators with inter-annotator agreement, and a larger labeled set (e.g. 300) for power.
- Fine-tune a small encoder on app-review sentiment and compare to zero-shot LLMs.
- Annotated reference topics or blind PM ratings to evaluate theme quality (H5).
- Hybrid routing: confirm the confidence cut-off from section 23 on a fresh labeled set and add disagreement-based escalation.
- Batch API and caching for hosted cost; quantization sweeps for local models; desktop GPU vs laptop.

## 31. Final conclusion

Measured on 900 real reviews across three unrelated apps, the architecture choice is a trade-off rather than a ranking. Sentiment accuracy on 30 independently human-labeled reviews: Frontier LLM (Claude Sonnet 5.5) 100% (95% CI 89% to 100%), Specialized ML 83% (95% CI 66% to 93%), Local LLM (Qwen3 4B) 77% (95% CI 59% to 88%). Statistically significant pairwise differences after Holm correction: B vs C. Median end-to-end throughput at n=900: Specialized ML 103.30 reviews/s, Local LLM (Qwen3 4B) 0.62 reviews/s, Frontier LLM (Claude Sonnet 5.5) 1.92 reviews/s. Balanced hybrid (simulated from saved predictions): Specialized ML labels every review and sends the least confident 41% to Claude; this matched Claude's 100% accuracy on the labeled reviews for about $0.42 per 1,000 reviews (Claude alone: $1.01). The share sent to Claude is a dial: lower it to spend less, raise it for more accuracy. The right default for an AI-native feedback product is to reserve frontier LLM calls for the steps where language understanding changes the decision, and to run everything else on fast, cheap, deterministic models. These conclusions are exploratory and hardware-specific.


---
**Hardware:** os: Windows 11 (10.0.26300), machine: AMD64, python: 3.12.10, cpu: 11th Gen Intel(R) Core(TM) i7-11850H @ 2.50GHz, cpu_physical_cores: 8, cpu_logical_cores: 16, ram_gb: 31.7, disk_free_gb: 499.7, torch_cuda: True, gpu: NVIDIA GeForce RTX 3070 Laptop GPU, gpu_vram_gb: 8.0, cuda_version: 12.6


**Model cards / docs:** https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest · https://huggingface.co/Qwen/Qwen3-Embedding-0.6B · https://ollama.com/library/qwen3 · https://docs.claude.com/en/docs/about-claude/models · https://hdbscan.readthedocs.io · https://github.com/JoMingyu/google-play-scraper
