# ProductLens Experimental Report

_Generated 2026-12-03 from saved results by `scripts/generate_report.py`. Exploratory research and educational project, not a formal academic study._

> **Status: human reference labeling incomplete (0/30).** Every accuracy, confidence interval, significance and H1/H4 statement below is PENDING or based on fewer labels. Complete labeling in the app and re-run `python scripts/generate_report.py`.

## 1. Executive summary

ProductLens turns public app reviews into ranked, evidence-linked product opportunities, and uses that workload to measure the trade-offs between three AI architectures performing identical tasks: a specialized ML stack (RoBERTa sentiment classifier + Qwen3 embeddings + HDBSCAN), a small local LLM (Qwen3 4B via Ollama) and a frontier hosted LLM (Claude Sonnet 5.5).

- Median end-to-end throughput at n=100: Specialized ML 31.84 reviews/s, Local LLM (Qwen3 4B) 0.77 reviews/s.
- Specialized ML processed reviews 41x faster than Local LLM (Qwen3 4B) (median of repeated warm trials).
- Specialized ML estimated electricity: $0.0002 per 1,000 reviews (assumes 120 W at $0.17/kWh).
- Local LLM (Qwen3 4B) estimated electricity: $0.0074 per 1,000 reviews (assumes 120 W at $0.17/kWh).


Hypothesis outcomes: H1 Pending; H2 Supported; H3 Supported; H4 Pending; H5 Inconclusive.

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

None was assumed true; each is classified Supported, Not supported or Inconclusive in section 26.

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

Labels completed: **0/30** (distribution: **PENDING**). Guidelines (shared verbatim with the LLM prompts): positive = primarily satisfaction; negative = primarily dissatisfaction; neutral = factual, balanced or no dominant sentiment; mixed = dominant sentiment if identifiable, else neutral; feature requests are labeled by expressed sentiment. Labels autosave and can be resumed.

## 14. Sentiment accuracy results

**PENDING**: requires human labels.

_Chart 01_accuracy_ci pending._
_Chart 08_confusion_matrices pending._

Accuracy and macro F1 count failed or missing predictions as incorrect. Macro F1 averages over the classes present in the reference set.

## 15. Confidence intervals and statistical significance

**PENDING**


With n = 30, a Wilson interval around 80% accuracy spans roughly 63% to 90%; only large gaps can be detected. A non-significant McNemar result does not show two pipelines are equivalent. Because the reference sample is stratified, these intervals describe this sample, not all reviews of these apps.

## 16. Effect sizes and practical significance

- Accuracy gaps (percentage points): **PENDING**

- Speed multipliers at n=100: A faster than B by 41.34x

- Cost ratios: **PENDING**

- Peak local memory: Specialized ML 3040.5 MB RAM, GPU device peak 7483.0 MB, Local LLM (Qwen3 4B) 2964.7 MB RAM, GPU device peak 7211.0 MB


Practical reading: a statistically detectable accuracy edge only matters if it changes decisions. A few points of sentiment accuracy rarely change which theme ranks first, while a 10x or 100x latency or cost gap changes what is feasible to run continuously, so the efficiency gaps carry more product weight than small accuracy differences.

## 17. Model agreement and disagreements

_No data yet._

_Chart 07_model_agreement pending._

_No data yet._

## 18. Theme discovery comparison

_No data yet._

_No data yet._

No independently annotated reference topics exist, so no theme-discovery accuracy is claimed. ARI/NMI measure how similarly two pipelines partition the same reviews (agreement, not correctness). Pipeline A themes are extractive (keywords and representative quotes); generative themes are model-written names and descriptions. Longer or more fluent names are not evidence of better themes.

## 19. Latency and repeated timing trials

| pipeline | sample_size | trials | median_s | mean_s | min_s | max_s | std_s | median_throughput | median_latency_per_review_ms | median_cost_usd | model_loading_s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A · Specialized ML | 100 | 3 | 3.141 | 2.956 | 1.788 | 3.937 | 1.086 | 31.839 | 31.41 | 0.0 | 16.37 |
| B · Local LLM | 100 | 2 | 129.852 | 129.852 | 124.35 | 135.355 | 7.782 | 0.772 | 1298.52 | 0.0 | 31.38 |

![Repeated trials](../charts/05_trial_distributions.png)
_Chart 02_accuracy_vs_latency pending._

Boundary: from first input text to validated sentiment labels and theme assignments for all apps; model download and loading are excluded and reported separately (`model_loading_s`). With five or fewer aggregate trials, P95 latency is not reported. Planned design: five trials at each size. To stay within the host laptop's thermal limits (it shut down once mid-run with the GPU idling at 85 C), the 900-review configuration ran three trials and a cool-down pause (GPU below 75 C) preceded each run; temperatures are stored in every run record.

Median stage timings (s):

| pipeline | sample_size | preprocessing | sentiment_inference | embedding | theme_discovery |
|---|---|---|---|---|---|
| A | 100 | 0.001 | 0.64 | 1.128 | 0.906 |
| B | 100 | 0.0 | 46.6 |  | 83.25 |

## 20. Scalability and throughput

_Chart 04_time_vs_size pending._
![Throughput](../charts/03_throughput.png)

Throughput = successfully processed reviews / end-to-end processing time.

## 21. API costs and local compute estimates

Total estimated API spend across all logged runs: **$0.00** (full experiment: $0.00), computed from provider-reported input, output and cache tokens at list prices verified 2026-12-03. Local pipelines incur no per-token charges; their electricity figures use measured duration but ASSUMED power draw and price, and exclude hardware depreciation.

| Pipeline | Basis | Per review | Per 100 | Per 1,000 | Per 10,000 (projected) | Per 100,000 (projected) |
|---|---|---|---|---|---|---|
| Specialized ML | measured time x ASSUMED power x ASSUMED price | $0.000000 | $0.0000 | $0.000 | $0.00 | $0.02 |
| Local LLM (Qwen3 4B) | measured time x ASSUMED power x ASSUMED price | $0.000007 | $0.0007 | $0.007 | $0.07 | $0.74 |
![Cost vs workload](../charts/06_cost_vs_workload.png)

## 22. Resource consumption

| pipeline | python_peak_rss_mb | ollama_peak_rss_mb | combined_local_peak_rss_mb | torch_peak_allocated_mb | gpu_device_peak_used_mb | gpu_device_baseline_mb | python_mean_cpu_pct | ollama_mean_cpu_pct | system_mean_cpu_pct |
|---|---|---|---|---|---|---|---|---|---|
| A | 3040.5 |  | 3040.5 | 1749.7 | 7483.0 | 7483.0 | 99.3 |  | 60.1 |
| B | 2862.7 | 103.8 | 2964.7 | 1621.2 | 7211.0 | 7211.0 | 11.2 | 4.3 | 92.0 |
![Memory](../charts/09_memory.png)

Pipeline B memory includes the separate Ollama server/runner processes. GPU memory is device-wide (includes any other process on the GPU, with the pre-run baseline recorded). Provider-side resources for Claude are unobservable and not estimated.

Reliability:

| pipeline | runs | predictions | failures | calls | failed_calls | retries | invalid_outputs | mean_unassigned | budget_stops | completion_rate |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 3 | 300 | 0 | 0 | 0 | 0 | 0 | 0.31 | 0 | 1.0 |
| B | 2 | 200 | 0 | 16 | 0 | 0 | 0 | 0.0 | 0 | 1.0 |

Output consistency across repeated trials (share of reviews with identical sentiment in every trial): Specialized ML: n=100 100.0%; Local LLM (Qwen3 4B): n=100 100.0%

## 23. Overall comparative findings

- Median end-to-end throughput at n=100: Specialized ML 31.84 reviews/s, Local LLM (Qwen3 4B) 0.77 reviews/s.
- Specialized ML processed reviews 41x faster than Local LLM (Qwen3 4B) (median of repeated warm trials).
- Specialized ML estimated electricity: $0.0002 per 1,000 reviews (assumes 120 W at $0.17/kWh).
- Local LLM (Qwen3 4B) estimated electricity: $0.0074 per 1,000 reviews (assumes 120 W at $0.17/kWh).

## 24. Secondary application-specific findings

**PENDING**

_Chart 10_app_breakdown pending._
Each app has about 10 human labels; these breakdowns are descriptive only and support no app-specific accuracy claims.

## 25. Product opportunity findings for each application

Weights 50/35/15 (frequency/negativity/recency) are **heuristic assumptions, not empirically validated coefficients**. Frequency = theme share relative to the app's largest theme; negativity = share of the theme's reviews labeled negative by the same pipeline; recency = share of the theme's reviews in the app's newest date quartile (0.25 = no trend). Sensitivity scenarios: baseline 50/35/15, demand-driven 70/20/10, dissatisfaction-driven 25/60/15, emerging-issue-driven 30/30/40, equal-weight. Ranking stability indicates robustness to weighting assumptions, not proof of business impact. Public review prevalence is not representative of the full customer base, and this score is not RICE.

_Chart 11_opportunities_A pending._
_Chart 12_sensitivity pending._

## 26. Hypothesis evaluation

| Hypothesis | Status | Basis |
|---|---|---|
| H1 | Pending | Needs human labels (0/30) and Pipeline C predictions. |
| H2 | Supported | A's slowest trial beat the other pipeline's fastest trial in 1/1 size-by-pipeline comparisons (median throughput reported in the timing table). |
| H3 | Supported | A estimated marginal cost $1.78e-07/review (assumed 120.0 W, $0.17/kWh) vs B $7.36e-06/review. Local values are estimates from assumed power draw; C is measured token usage x list price. |
| H4 | Pending | Needs human labels on hard/ambiguous cases. |
| H5 | Inconclusive | No independently annotated reference topics or completed human rubric; only descriptive and agreement evidence exists. |

## 27. Product management implications

- Specialized models finished 100 reviews in 3.1s, fast enough for real-time dashboards and re-analysis on every filter change; the generative pipelines suit batch or scheduled jobs.
- Sentiment is a commodity task; the differentiating PM value is in theme naming, evidence linking and prioritization logic, which is where generative models add qualitative value and where a hybrid (cheap model for volume, LLM for interpretation) is the natural design.
- Keep scoring deterministic and auditable: LLMs propose themes, code computes priority, humans validate.

## 28. Architecture recommendations by use case

| Use case | Recommended architecture | Why |
|---|---|---|
| High-volume, real-time sentiment tagging | Specialized classifier | Highest throughput, near-zero marginal cost, deterministic, runs offline |
| Privacy-sensitive or offline analysis | Specialized models or local LLM | Data never leaves the device; no per-token cost; slower for generative tasks on laptop hardware |
| Exploratory research, rich theme naming, executive summaries | Frontier LLM | Best language understanding and coherent naming per call; pay per token and network latency |
| Production feedback intelligence | Hybrid: embeddings/clustering + classifier for volume, frontier LLM to interpret top clusters | Most of the speed/cost benefit of specialized models with LLM-quality interpretation where it matters |

## 29. Limitations and potential biases

- Exploratory study; 0 single-annotator human labels; low statistical power.
- Public review selection bias (vocal, extreme experiences; newest-review window; >= 4 words rule).
- Domain differences across apps; ~10 labels per app.
- RoBERTa trained on tweets, not app reviews.
- Hardware-specific timings on a thermally constrained laptop GPU (RTX 3070 Laptop); trials at n=900 reduced to three; cool-down pauses between runs.
- Claude latency includes network and provider queueing; provider infrastructure is uncontrolled.
- Local electricity costs use assumed power draw.
- Source substitution: Apple App Store feed returned no data, so all reviews are from Google Play.
- Theme quality has no independent reference annotation; H5 remains descriptive.
- Generative outputs can vary run to run; repeated-trial label consistency is reported.

## 30. Opportunities for future research

- Multiple annotators with inter-annotator agreement, and a larger labeled set (e.g. 300) for power.
- Fine-tune a small encoder on app-review sentiment and compare to zero-shot LLMs.
- Annotated reference topics or blind PM ratings to evaluate theme quality (H5).
- Hybrid routing: specialized model first, escalate low-confidence or disagreement cases to an LLM; measure cost/accuracy frontier.
- Batch API and caching for hosted cost; quantization sweeps for local models; desktop GPU vs laptop.

## 31. Final conclusion

Measured on 900 real reviews across three unrelated apps, the architecture choice is a trade-off rather than a ranking. Median end-to-end throughput at n=100: Specialized ML 31.84 reviews/s, Local LLM (Qwen3 4B) 0.77 reviews/s. Specialized ML processed reviews 41x faster than Local LLM (Qwen3 4B) (median of repeated warm trials). Specialized ML estimated electricity: $0.0002 per 1,000 reviews (assumes 120 W at $0.17/kWh). The right default for an AI-native feedback product is to reserve frontier LLM calls for the steps where language understanding changes the decision, and to run everything else on fast, cheap, deterministic models. These conclusions are exploratory and hardware-specific.


---
**Hardware:** os: Windows 11 (10.0.26300), machine: AMD64, python: 3.12.10, cpu: 11th Gen Intel(R) Core(TM) i7-11850H @ 2.50GHz, cpu_physical_cores: 8, cpu_logical_cores: 16, ram_gb: 31.7, disk_free_gb: 503.6, torch_cuda: True, gpu: NVIDIA GeForce RTX 3070 Laptop GPU, gpu_vram_gb: 8.0, cuda_version: 12.6


**Model cards / docs:** https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest · https://huggingface.co/Qwen/Qwen3-Embedding-0.6B · https://ollama.com/library/qwen3 · https://docs.claude.com/en/docs/about-claude/models · https://hdbscan.readthedocs.io · https://github.com/JoMingyu/google-play-scraper
