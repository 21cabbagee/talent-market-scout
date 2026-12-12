# Architecture Decision Records (ADRs)

## ADR-001: Gemini Flash-Class Models with Retry and Lite Fallback
- **Context:** The workflow makes multiple structured-output and tool-calling requests per run while targeting Free Tier latency and cost constraints.
- **Decision:** Configure `GEMINI_MODEL` and `GEMINI_FALLBACK_MODEL` in `src/scout/config.py` (with `.env` using active AI Studio Free Tier Flash-class models `gemini-3.8-flash` and `gemini-3.5-flash-lite`), wrapped by `_invoke_structured_with_fallback` in `src/scout/nodes.py` and `_invoke_structured` in `src/scout/analysis.py` (retry once with validation error feedback, then fall back to `GEMINI_FALLBACK_MODEL`).
- **Consequence:** Keeps per-run cost at zero on Free Tier while surviving transient schema errors or primary-model daily quota limits (demonstrated when Run 2 fell back cleanly after hitting the 20 RPD quota on `gemini-3.8-flash`).

## ADR-002: Custom `_merge_postings` and `_merge_batch_extractions` Reducers with `__reset__` Sentinel
- **Context:** The broaden-and-refetch loop accumulates postings across rounds, and `dedupe_node` must replace the raw list with deduplicated postings rather than appending duplicates back onto it; similarly, parallel `Send` branches accumulate into `batch_extractions`, which must be cleared before a new analysis pass.
- **Decision:** Define `_merge_postings` and `_merge_batch_extractions` in `src/scout/state.py` to append incoming lists by default, or replace the state list (stripping the sentinel) whenever `incoming[0].get("__reset__")` is truthy.
- **Consequence:** Enables safe parallel accumulation in `fetch_node` and `extract_batch_node` alongside deterministic in-place replacement in `dedupe_node` and `prepare_analysis_node`.

## ADR-003: Deterministic Python Math vs. LLM Extraction
- **Context:** LLMs routinely miscalculate medians, linear-interpolated percentiles, and percentages over dozens or hundreds of job descriptions.
- **Decision:** Restrict Gemini to unstructured entity/skill extraction (`extract_batch_entities` returning `BatchExtraction`) and compute all counts, median posting age (`median_age_days`), top 5 employers, per-posting deduplicated skill shares (`SKILL_ALIASES`), and compensation percentiles (`P25`, `median`, `P75`) in `compute_market_stats` (`src/scout/analysis.py`).
- **Consequence:** Every quantitative claim is 100% reproducible and independently auditable by `scripts/verify_brief.py` against raw Adzuna JSON snapshots.

## ADR-004: Two-Stage Posting Deduplication (`dedupe_postings`)
- **Context:** Querying multiple `title_variants` across pages frequently returns overlapping or re-posted listings under both identical and distinct Adzuna IDs.
- **Decision:** Implement two-stage deduplication in `src/scout/tools.py`: first drop exact Adzuna `id` duplicates, then drop normalized `(_normalize_text(title), _normalize_text(company), _normalize_text(location))` duplicates.
- **Consequence:** Prevents syndicated or cross-query duplicates from inflating demand counts or skewing `route_after_dedupe` thresholds (e.g., Run 1 reduced 181 raw results to 162 unique postings; Run 2 reduced 110 raw results to 73 unique postings).

## ADR-005: Exclude Adzuna Predicted Salaries (`salary_is_predicted=True`) and Partial Bounds
- **Context:** Adzuna backfills missing pay fields with algorithmic predictions flagged by `salary_is_predicted="1"` and occasionally provides only one bound (`salary_min` or `salary_max`).
- **Decision:** Parse `salary_is_predicted` to `bool` in `normalize_adzuna_job`, exclude any posting where `salary_is_predicted=True` or either bound is `None` in `compute_market_stats`, and log the exclusion in `assumptions`.
- **Consequence:** Prevents synthetic estimates from polluting real employer compensation benchmarks, even though it reduces `disclosed_count` (e.g., 9.9% in Bangalore, 20.5% in Austin).

## ADR-006: Parallel `Send` API Fan-Out in Chunks of 50 (`BATCH_SIZE = 50`)
- **Context:** Large searches (over `PARALLEL_THRESHOLD = 200` postings) exceed comfortable single-prompt extraction sizes and risk timeouts or dropped items.
- **Decision:** Split postings via `chunk_postings(postings, batch_size=50)` in `src/scout/analysis.py` and dispatch `[Send("extract_batch", {"batch_index": idx, "batch_postings": chunk}) ...]` in `route_to_batches` (`src/scout/nodes.py`), reducing into `aggregate_analysis_node`.
- **Consequence:** Scales cleanly to 250+ postings (`tests/test_analysis.py` verifies 5 concurrent batches of 50) without exceeding LLM context limits.

## ADR-007: Post-Generation Numeric Grounding Validator (`validate_brief_numbers`) and Template Fallback
- **Context:** Even when prompted with aggregated JSON, an LLM can still hallucinate a percentage or salary number when writing prose.
- **Decision:** Pass only `analysis_results` (never raw postings) to `generate_market_brief` (`src/scout/brief.py`), scan every numeric token in `render_brief_markdown(brief)` via `validate_brief_numbers` against `extract_allowed_numbers(stats)` (within `0.05` tolerance), retry once with exact ungrounded-number feedback, fall back to `GEMINI_FALLBACK_MODEL`, and finally fall back to `build_fallback_brief`.
- **Consequence:** Guarantees zero ungrounded numbers ever reach `brief.json` or `brief.md`, even if both Gemini models fail or hallucinate.

## ADR-008: LangGraph `InMemoryStore` for Cross-Run Currency Preferences
- **Context:** `MemorySaver` scopes checkpoints strictly to a single `thread_id`, so a user's preferred reporting currency (e.g., `"USD"` vs `"INR"`) would otherwise be forgotten on their next search.
- **Decision:** Compile `build_graph` (`src/scout/graph.py`) with `InMemoryStore()`, persist explicit currencies to `("preferences", user_id)` in `check_clarity_node` and `apply_answers_node`, and load saved preferences in `intake_node` when no currency is explicitly stated.
- **Consequence:** Preserves user currency preferences across independent threads while keeping explicit per-request overrides authoritative.
