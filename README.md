# Talent Market Scout

An automated talent market intelligence agent built with **LangGraph**, **Google Gemini**, and the **Adzuna Jobs API**. Given a hiring request (such as `"Data Analyst, Bangalore"` or `"Engineer, Texas"`), the agent detects ambiguity, pauses for human-in-the-loop clarification when needed, plans and fetches live job postings with bounded retries, performs deterministic Python compensation and skill analytics, validates numeric grounding, and outputs structured `brief.json` and `brief.md` deliverables.

## Architecture

```mermaid
flowchart TD
    START(["START"]) --> intake["intake_node (init defaults & load InMemoryStore currency)"]
    intake --> check_clarity["check_clarity_node (ClarifyingDecision)"]
    check_clarity -->|ambiguous & not done| ask_user["ask_user_node (interrupt)"]
    ask_user -->|Command resume| apply_answers["apply_answers_node (merge & save currency)"]
    apply_answers --> plan_search["plan_search_node (SearchPlan)"]
    check_clarity -->|clear or done| plan_search
    plan_search --> fetch["fetch_node (bind_tools search_jobs, max 4 calls)"]
    fetch --> dedupe["dedupe_node (ID + normalized title/company/location)"]
    dedupe -->|below target & retries < 2| broaden["broaden_search_node (widen days, location, titles)"]
    broaden --> fetch
    dedupe -->|target met or retries == 2| prepare["prepare_analysis_node (reset batch_extractions)"]
    prepare -->|non-empty: Send x N| extract["extract_batch_node (<= 50 postings/batch)"]
    prepare -->|empty postings| aggregate["aggregate_analysis_node (deterministic Python math)"]
    extract --> aggregate
    aggregate --> write_brief["write_brief_node (MarketBrief + numeric grounding)"]
    write_brief --> END(["END"])

    checkpointer[("MemorySaver (thread_id checkpoints)")] -.-> ask_user
    store[("InMemoryStore (user_id currency preferences)")] -.-> intake
    store -.-> apply_answers
```

## State Schema (`ScoutState` in `src/scout/state.py`)

| Field | Type / Reducer | Purpose |
| --- | --- | --- |
| `raw_request` | `str` | Original hiring request entered by the user. |
| `user_id` | `Optional[str]` | Identifier for `InMemoryStore` currency preferences (`"default_user"` if omitted). |
| `role` | `Optional[str]` | Resolved job role / engineering specialization. |
| `location` | `Optional[str]` | Target city, metro, or region for job search. |
| `seniority` | `Optional[str]` | Extracted seniority level if specified (e.g., `"Senior"`). |
| `work_mode` | `Optional[str]` | Extracted work mode (`remote`, `hybrid`, `on-site`) if specified. |
| `currency` | `str` | Reporting currency code (defaults to `"INR"` or loaded from `InMemoryStore`). |
| `clarifying_questions` | `list[str]` | 1–3 targeted questions emitted when the request is ambiguous. |
| `clarification_answers` | `Optional[Any]` | Raw answer payload returned by `interrupt()` / `Command(resume=...)`. |
| `clarification_done` | `bool` | Single-round guard preventing repeat clarification loops. |
| `search_plan` | `Optional[dict[str, Any]]` | Structured `SearchPlan` (`title_variants`, `location`, `country_code`, `max_days_old`, `target_count`). |
| `postings` | `Annotated[list[dict[str, Any]], _merge_postings]` | Accumulated normalized postings; replaced when an entry has `{"__reset__": True}`. |
| `fetch_attempts` | `int` | Count of `broaden_search` retries executed (capped at `2`). |
| `save_raw` | `bool` | Enables persisting raw Adzuna JSON snapshots to disk. |
| `raw_save_dir` | `Optional[str]` | Optional override directory for raw Adzuna JSON snapshots. |
| `batch_extractions` | `Annotated[list[dict[str, Any]], _merge_batch_extractions]` | Accumulated LLM entity/skill extractions across parallel `Send` batches (`__reset__`-capable). |
| `analysis_results` | `Optional[dict[str, Any]]` | Deterministic Python market metrics (`total_postings`, `median_age_days`, `top_employers`, `compensation`, `top_skills`, `assumptions`). |
| `output_dir` | `Optional[str]` | Optional output directory where `write_brief_node` writes `brief.json` and `brief.md`. |
| `brief` | `Optional[dict[str, Any]]` | Final validated `MarketBrief` dictionary. |
| `run_notes` | `Annotated[list[str], operator.add]` | Chronological audit log of clarity, retries, FX/hourly assumptions, and grounding fallbacks. |
| `status` | `str` | Current lifecycle status (`intake`, `clear`, `needs_clarification`, `planned`, `fetched`, `deduped`, `broadened`, `analysing`, `analysed`, `completed`). |

## Two-Minute Setup

Requires **Python 3.11–3.13** (`pydantic==2.10.6` / `pydantic-core==2.27.2` has prebuilt wheels up to Python 3.13).

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
export PYTHONPATH=src
```

Fill in `.env` with your free-tier keys:
- `GOOGLE_API_KEY` from [Google AI Studio](https://aistudio.google.com/) (`GEMINI_MODEL` / `GEMINI_FALLBACK_MODEL` — e.g. `gemini-3.8-flash` and `gemini-3.5-flash-lite` on the current AI Studio Free Tier, or `gemini-2.5-flash-lite`)
- `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` from the [Adzuna Developer Portal](https://developer.adzuna.com/)

## How to Run

### Run Tests (Offline)

```bash
PYTHONPATH=src .venv/bin/python -m pytest -v
```

### Run Robustness Suite (All 9 Edge Cases, Offline)

```bash
PYTHONPATH=src .venv/bin/python scripts/run_robustness.py
```

### Run Live End-to-End Sample Generation & Independent Verification

```bash
PYTHONPATH=src .venv/bin/python scripts/generate_samples.py
PYTHONPATH=src .venv/bin/python scripts/verify_brief.py
```

### Launch the Streamlit UI

```bash
PYTHONPATH=src .venv/bin/streamlit run app.py
```

### Resume a Paused Graph Programmatically

```python
from langgraph.types import Command
from scout.graph import build_graph

graph = build_graph()
config = {"configurable": {"thread_id": "demo-thread-1"}}

# 1. Ambiguous request pauses at ask_user_node via interrupt()
graph.invoke({"raw_request": "Engineer, Texas", "user_id": "hiring_mgr_1"}, config=config)
snapshot = graph.get_state(config)
questions = snapshot.tasks[0].interrupts[0].value["questions"]

# 2. Resume the exact thread with the user's clarification
final_state = graph.invoke(
    Command(resume="Senior Backend Software Engineer in Austin, Texas, paid in USD"),
    config=config,
)
```

## Adzuna API v1 Specification

### Search Endpoint

```http
GET https://api.adzuna.com/v1/api/jobs/{country}/search/{page}
```

- `{country}`: 2-letter lowercase ISO country code (e.g., `in`, `us`, `gb`, `ca`, `au`, `de`, `fr`, `nl`, `sg`).
- `{page}`: 1-indexed page number (`>= 1`).

### Query Parameters

| Parameter | Description |
| --- | --- |
| `app_id` | Adzuna Developer Application ID (`ADZUNA_APP_ID`). |
| `app_key` | Adzuna Developer Application Key (`ADZUNA_APP_KEY`). |
| `what` | Job title or keyword search query. |
| `where` | Target city, region, or location string. |
| `max_days_old` | Maximum posting age in days (default `30`). |
| `results_per_page` | Number of postings per page (maximum `50`). |
| `content-type` | Set to `application/json`. |

### Response `results[]` Fields

| Field | Type / Format | Notes |
| --- | --- | --- |
| `id` | `string` | Unique Adzuna posting identifier. |
| `title` | `string` | Job title. |
| `company.display_name` | `string` | Employer display name. |
| `location.display_name` | `string` | Normalized location label. |
| `created` | `string` (ISO 8601) | Timestamp when the posting was created. |
| `description` | `string` | Job description snippet or text. |
| `salary_min` | `number \| null` | Minimum disclosed/predicted salary. |
| `salary_max` | `number \| null` | Maximum disclosed/predicted salary. |
| `salary_is_predicted` | `"0"` \| `"1"` | String flag parsed to boolean (`true` if `"1"`). |
| `redirect_url` | `string` | Direct URL to the Adzuna job listing. |

## Confidence Thresholds & Analytical Caveats

### Confidence Tiers (`src/scout/brief.py`)

| Confidence | Posting Sample Size | Justification |
| --- | --- | --- |
| `High` | `>= 30` postings | Strong sample size where median pay and top-skill frequencies stabilize against single-employer skew. |
| `Medium` | `10` to `29` postings | Directional evidence suitable for benchmarking, presented with a sample-size caveat. |
| `Low` | `< 10` postings | Thin evidence; directional signal only. |

### Known Limitations

- **Demand-only signal:** Job postings measure active employer demand, not the size or availability of the candidate supply pool.
- **Predicted salaries excluded:** Adzuna postings with `salary_is_predicted=True` or missing either `salary_min` or `salary_max` are excluded from compensation percentiles (`P25`, `median`, `P75`), so low disclosure rates (e.g., 9.9% in Bangalore, 20.5% in Austin) narrow the pay sample.
- **Hourly pay heuristic:** In `src/scout/tools.py`, disclosed salaries with `salary_max < 500` (or `salary_min < 500` when `salary_max` is absent) are inferred as `"hour"` and annualized at `HOURS_PER_YEAR = 2000`.
- **Static FX rates:** Mixed-currency compensation is normalized using a fixed static table (`FX_TO_INR` in `src/scout/analysis.py`) rather than live market exchange rates.
- **Free-tier API quotas:** Google AI Studio Free Tier models enforce daily request limits (e.g., 20 RPD on `gemini-3.8-flash`, triggering automatic fallback to `GEMINI_FALLBACK_MODEL` and `build_fallback_brief`), and Adzuna unbilled evaluation keys allow 25 test calls.

## Project Layout

- `src/scout/`: Core package (`config.py`, `state.py`, `schemas.py`, `tools.py`, `analysis.py`, `brief.py`, `nodes.py`, `graph.py`).
- `scripts/`: `generate_samples.py`, `verify_brief.py`, `run_robustness.py`.
- `samples/`: Saved live runs (`run1_clear_data_analyst_bangalore/`, `run2_ambiguous_engineer_texas/`) and 9-case offline artifacts (`robustness/`).
- `tests/`: Automated pytest suite (`39` tests across schemas, tools, clarify flow, plan/fetch, analysis, brief grounding, robustness, samples, and extras).
- `app.py`: Standalone Streamlit UI.
