# Live Interview Prep & 3-Minute Demo Script

## 12 Likely Live-Interview Questions

1. **Why use LangGraph `StateGraph` instead of a plain Python script or single ReAct loop?**
   `build_graph` (`src/scout/graph.py`) gives explicit control over branching (`check_clarity -> ask_user | plan_search`), bounded retry loops (`broaden_search -> fetch` capped at `MAX_BROADEN_RETRIES = 2`), and stateful pause/resume via `MemorySaver`. A plain script cannot natively checkpoint and resume mid-flight on `interrupt()`, while an unconstrained ReAct loop risks burning API quota without deterministic stop conditions.

2. **How does the human-in-the-loop pause work, and what happens under the hood on resume?**
   When `check_clarity_node` returns `is_clear=False` with 1–3 questions, `route_after_clarity` routes to `ask_user_node` (`src/scout/nodes.py`), which calls `interrupt({"questions": questions})` and persists state in `MemorySaver` keyed by `thread_id`. On `graph.invoke(Command(resume=...), config)`, LangGraph re-executes `ask_user_node` from line 1 (with `interrupt()` returning the resume payload), which is why `ask_user_node` has zero side effects before `interrupt()`.

3. **How do you prevent an infinite clarification loop if the user replies with `"anywhere"`?**
   `apply_answers_node` (`src/scout/nodes.py`) parses the answer via `ClarifiedFields`, sets `is_vague_answer=True` when non-committal, appends the vagueness note to `run_notes`, and unconditionally sets `clarification_done=True`. Because `route_after_clarity` checks `not state.get("clarification_done")`, the graph never routes back to `ask_user_node` a second time.

4. **How do you prevent LLM tool-calling from burning through Adzuna's free-tier quota?**
   `fetch_node` (`src/scout/nodes.py`) binds `[search_jobs]` via `_get_llm().bind_tools([search_jobs])` but slices returned tool calls at `MAX_TOOL_CALLS_PER_ROUND = 4`, and `route_after_dedupe` caps broadening via `MAX_BROADEN_RETRIES = 2`. Inside `src/scout/tools.py`, `fetch_adzuna_jobs` also caps HTTP retries on 429/5xx/timeouts at `MAX_RETRIES = 3` with exponential backoff (`backoff_base * 2**(attempt-1)`).

5. **Why does `ScoutState` use custom `_merge_postings` and `_merge_batch_extractions` reducers with `__reset__`?**
   `fetch_node` and parallel `Send("extract_batch", ...)` branches need additive list reducers (`existing + incoming`) across rounds and concurrent workers (`src/scout/state.py`). However, `dedupe_node` and `prepare_analysis_node` need to replace the accumulated list cleanly, so passing `[{"__reset__": True}, *deduped]` triggers replacement while preserving standard reducer semantics elsewhere.

6. **How do you prevent the LLM from hallucinating numbers in the final brief?**
   First, `compute_market_stats` (`src/scout/analysis.py`) computes every metric deterministically in Python, and `generate_market_brief` (`src/scout/brief.py`) passes only `analysis_results` (never raw postings) to Gemini. Second, `validate_brief_numbers` extracts every numeric token from `render_brief_markdown(brief)` and checks it against `extract_allowed_numbers(stats)` within `0.05` tolerance—retrying on mismatch, falling back to `GEMINI_FALLBACK_MODEL`, and finally using `build_fallback_brief`.

7. **How do you handle Adzuna's predicted salaries, hourly rates, and mixed currencies?**
   `normalize_adzuna_job` (`src/scout/tools.py`) parses `salary_is_predicted` (`"0"`/`"1"`) to `bool` and infers `"hour"` if `salary_max < 500` (else `"year"`). `compute_market_stats` (`src/scout/analysis.py`) excludes `salary_is_predicted=True` and incomplete bounds, annualizes `"hour"` pay by `HOURS_PER_YEAR = 2000`, converts foreign currencies via `FX_TO_INR`, computes linear-interpolated `P25`/`median`/`P75`, and logs every rule in `assumptions`.

8. **How do you avoid double-counting skills in verbose job descriptions or syndicated listings?**
   First, `dedupe_postings` (`src/scout/tools.py`) deduplicates by Adzuna `id` and then by normalized `(title, company, location)`. Second, `compute_market_stats` normalizes each skill through `SKILL_ALIASES` (`normalize_skill`) and tracks a per-posting `set` so `"Kubernetes"` / `"k8s"` repeated five times in one job description still counts once toward `share_pct`.

9. **Why use LangGraph's `Send` API for analysis, and how is it wired?**
   In `src/scout/nodes.py`, `route_to_batches` splits postings via `chunk_postings(postings, batch_size=50)` (`BATCH_SIZE = 50`, `PARALLEL_THRESHOLD = 200`) and emits `[Send("extract_batch", {"batch_index": idx, "batch_postings": chunk}) ...]` so batches run concurrently and merge into `batch_extractions` before `aggregate_analysis_node` runs. `tests/test_analysis.py` verifies 250 postings fan out into 5 parallel batches of 50.

10. **What are your confidence thresholds and why those exact numbers?**
    Defined in `src/scout/brief.py` (`assign_confidence`): `High` (`>= CONFIDENCE_HIGH_MIN = 30`), `Medium` (`10–29`, `CONFIDENCE_MEDIUM_MIN = 10`), and `Low` (`< 10`). Thirty postings approximates where median compensation and top-skill shares stabilize against single-employer spikes, 10–29 gives directional signal with caveats, and under 10 flags thin inventory.

11. **How can an evaluator verify that `samples/` numbers weren't fabricated?**
    Both live runs saved raw API snapshots under `samples/run1_clear_data_analyst_bangalore/raw/` and `samples/run2_ambiguous_engineer_texas/raw/`. Running `PYTHONPATH=src .venv/bin/python scripts/verify_brief.py` independently re-normalizes, deduplicates, and recomputes counts and `P25`/`median`/`P75` pay from those raw JSON files and asserts exact parity with `brief.json` (`162` Bangalore postings, median `INR 1,425,000`; `73` Austin postings, median `USD 167,390`).

12. **How does `InMemoryStore` cross-run currency memory interact with `MemorySaver`?**
    `MemorySaver` checkpoints state per `thread_id` (enabling `interrupt()`/`Command(resume=...)` within a single run), whereas `InMemoryStore` (`src/scout/graph.py`) stores user preferences across separate threads under `("preferences", user_id)`. When `check_clarity_node` or `apply_answers_node` sees an explicit currency, it calls `store.put(...)`, and subsequent runs for that `user_id` without a stated currency load it in `intake_node`.

---

## 3-Minute Demo Walkthrough Script

- **0:00–0:30 — Problem & Repo Overview (`README.md`, `app.py`)**
  - Introduce Talent Market Scout: turns a hiring request into a verified, numeric-grounded `MarketBrief` (`brief.json` + `brief.md`) from live Adzuna postings.
  - Show the Mermaid diagram in `README.md` and the two live sample directories (`samples/run1_clear_data_analyst_bangalore/` and `samples/run2_ambiguous_engineer_texas/`).

- **0:30–1:15 — LangGraph State, Nodes & Routing (`src/scout/state.py`, `src/scout/graph.py`, `src/scout/nodes.py`)**
  - Walk through `ScoutState` reducers (`_merge_postings` and `_merge_batch_extractions` with `__reset__`) and `build_graph(checkpointer=..., store=...)`.
  - Highlight `check_clarity_node` -> `route_after_clarity` branching, bounded `fetch_node` (`MAX_TOOL_CALLS_PER_ROUND = 4`), `dedupe_node`, and `broaden_search_node` (`MAX_BROADEN_RETRIES = 2`).

- **1:15–2:00 — Human-in-the-Loop `interrupt()` + `InMemoryStore` (`samples/run2_ambiguous_engineer_texas/`, `app.py`)**
  - Compare Run 1 (`"Data Analyst, Bangalore"` -> `run_log.txt` showing `Questions asked: none`) vs. Run 2 (`"Engineer, Texas"` -> `questions.json` captured at `ask_user_node`, resumed via `Command(resume="Senior Backend Software Engineer in Austin, Texas, paid in USD")`).
  - Point out `ask_user_node` has zero side effects before `interrupt()` and how `InMemoryStore` remembers `user_id` currency preferences across threads (also wired into `app.py`).

- **2:00–2:40 — Python-Only Math, `Send` Batching & Grounding Proof (`src/scout/analysis.py`, `src/scout/brief.py`, `scripts/verify_brief.py`)**
  - Show `route_to_batches` fanning out 50-posting chunks via `Send`, `compute_market_stats` excluding `salary_is_predicted=True`, annualizing hourly rates (`* 2000`), and deduplicating `SKILL_ALIASES` per posting.
  - Run `PYTHONPATH=src .venv/bin/python scripts/verify_brief.py` and `PYTHONPATH=src .venv/bin/python -m pytest -v` live on screen to prove exact parity with `brief.json` and 39/39 green tests.

- **2:40–3:00 — Honest Failure Modes & What's Next (`WRITEUP.md`)**
  - Call out the core limitation: postings measure employer demand (not candidate supply), and low salary disclosure rates (`9.9%` Bangalore, `20.5%` Austin) narrow pay samples.
  - Summarize next steps: live FX rates, multi-board aggregation, SQLite/Postgres checkpointer + store, and candidate supply proxies.
