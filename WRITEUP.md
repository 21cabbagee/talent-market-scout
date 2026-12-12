# Talent Market Scout — Engineering Write-Up

## Architecture

Talent Market Scout is orchestrated as an explicit LangGraph `StateGraph` (`build_graph` in `src/scout/graph.py`) operating over a typed `ScoutState` (`src/scout/state.py`). List fields that accumulate across loops or parallel branches use custom reducers: `_merge_postings` and `_merge_batch_extractions` append incoming items by default and replace the list cleanly whenever an item carries `{"__reset__": True}` (used after two-stage deduplication in `dedupe_node` and before map-reduce extraction in `prepare_analysis_node`), while `run_notes` uses `operator.add` to preserve a chronological audit trail.

A core architectural boundary separates **LLM reasoning** from **deterministic Python math**:
- Gemini Flash-class models (`settings.gemini_model` with automatic retry + fallback to `settings.gemini_fallback_model`) only perform structured classification (`ClarifyingDecision`), query planning (`SearchPlan`), bounded tool selection (`llm.bind_tools([search_jobs])` capped at `MAX_TOOL_CALLS_PER_ROUND = 4`), unstructured entity/skill extraction (`BatchExtraction`), and narrative synthesis (`MarketBrief`).
- For large inventories (`BATCH_SIZE = 50`, designed for `> 200` postings), `route_to_batches` fans out chunks via LangGraph's `Send("extract_batch", ...)` API so batches execute concurrently and reduce into `batch_extractions`.
- `compute_market_stats` (`src/scout/analysis.py`) computes every metric deterministically in Python: median posting age, top 5 employers, per-posting deduplicated top 10 skills using `SKILL_ALIASES`, and compensation percentiles (`P25`, `median`, `P75`) excluding `salary_is_predicted=True`. Finally, `generate_market_brief` (`src/scout/brief.py`) passes only `analysis_results` (never raw postings) to Gemini and runs `validate_brief_numbers` to reject fabricated numbers, escalating to `build_fallback_brief` if grounding fails.

## Human-in-the-loop

Request triage happens in `check_clarity_node` (`src/scout/nodes.py`), which enforces that both a concrete job discipline (not `"Engineer"` alone) and an actionable market location (not `"Texas"` alone) are present. When either is missing, `route_after_clarity` routes to `ask_user_node`.

`ask_user_node` pauses execution via LangGraph's native `interrupt({"questions": questions})`, checkpointed by `MemorySaver` keyed on `thread_id`. Because LangGraph re-executes an interrupted node from line 1 when resumed with `Command(resume=...)`, `ask_user_node` performs **zero side effects before `interrupt()`**—it reads `clarifying_questions`, yields the interrupt payload, and only writes `clarification_answers` once resumed. `apply_answers_node` then merges the response using `ClarifiedFields`, logs any vague answer (such as `"anywhere"`) into `run_notes`, persists any explicit currency into LangGraph's `InMemoryStore` (`("preferences", user_id)`), and sets `clarification_done=True`. That flag acts as a single-round guard in `route_after_clarity` so the user is never trapped in a second clarification loop.

## Failure modes

- **Demand-only signal vs. candidate supply:** Adzuna postings reflect active employer requisitions, not candidate availability, talent pool depth, or passive-candidate openness. Every rendered brief includes `DEMAND_ONLY_CAVEAT` so hiring teams do not treat requisition volume as supply data.
- **Low salary disclosure rates skewing benchmarks:** Excluding `salary_is_predicted=True` and incomplete bounds keeps pay benchmarks honest, but leaves small compensation samples (for example, `16 / 162` postings or `9.9%` in `samples/run1_clear_data_analyst_bangalore`, and `15 / 73` or `20.5%` in `samples/run2_ambiguous_engineer_texas`), which may skew toward larger enterprises that publish pay bands.
- **Hourly pay `< 500` heuristic (`src/scout/tools.py`):** Inferring `"hour"` when `salary_max < 500` (and annualizing by `HOURS_PER_YEAR = 2000`) works well for USD/GBP/EUR/INR rates, though unusual monthly or daily contractor figures or ultra-low-denomination inputs could be misclassified without explicit period metadata from Adzuna.
- **Static FX conversion table (`FX_TO_INR` in `src/scout/analysis.py`):** Mixed-currency normalization uses documented static rates (`USD: 84.0`, `GBP: 107.0`, `EUR: 91.0`, etc.) rather than live exchange feeds, introducing drift over time.
- **Single-round clarification ceiling:** By design, `clarification_done=True` prevents infinite loops after one pause; if a user replies `"anywhere"` or `"not sure"`, the agent logs the ambiguity and proceeds with broader defaults rather than re-prompting.
- **Free-tier quota exhaustion:** During Run 2 of `scripts/generate_samples.py`, `gemini-3.8-flash` hit its 20 RPD Free Tier quota, exercising automatic fallback to `gemini-3.5-flash-lite` and `build_fallback_brief`.

## What's next

1. **Live FX rate fetching:** Replace the static `FX_TO_INR` dictionary with a daily-cached FX endpoint (with static fallback) so cross-currency conversions stay current.
2. **Multi-source job board aggregation:** Add additional connectors (e.g., Greenhouse/Lever public boards or regional APIs) behind the same `Posting` schema and two-stage `dedupe_postings` pipeline to reduce single-aggregator bias.
3. **Persistent checkpointer and Store backend:** Swap `MemorySaver` and `InMemoryStore` in `build_graph(checkpointer=..., store=...)` for SQLite or PostgreSQL-backed implementations so paused threads and user preferences survive process restarts.
4. **Candidate supply proxy signals:** Incorporate complementary supply indicators (public developer/graduate counts, regional talent density, or posting age-to-fill trends) alongside requisition volume.
5. **Optional search-plan approval pause:** Add a configurable `interrupt()` checkpoint after `plan_search_node` for power users who want to edit `title_variants` or `target_count` before querying live APIs.
