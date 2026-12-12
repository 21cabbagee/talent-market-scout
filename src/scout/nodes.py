"""LangGraph nodes and routing functions for the Talent Market Scout Agent."""

import json
import re
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.store.base import BaseStore
from langgraph.types import Send, interrupt
from pydantic import BaseModel, Field

from scout.analysis import chunk_postings, compute_market_stats, extract_batch_entities
from scout.brief import generate_market_brief
from scout.config import settings
from scout.schemas import ClarifyingDecision, SearchPlan
from scout.state import ScoutState
from scout.tools import dedupe_postings, search_jobs, use_raw_save_dir

MAX_TOOL_CALLS_PER_ROUND = 4
MAX_BROADEN_RETRIES = 2

COUNTRY_NAMES = {
    "in": "India",
    "us": "United States",
    "gb": "UK",
    "ca": "Canada",
    "au": "Australia",
    "de": "Germany",
    "fr": "France",
    "nl": "Netherlands",
    "sg": "Singapore",
}


def _get_llm(model_name: str | None = None, temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """Instantiate Google Gemini Flash chat model using configured API key."""
    return ChatGoogleGenerativeAI(
        model=model_name or settings.gemini_model,
        google_api_key=settings.google_api_key,
        temperature=temperature,
    )


def _invoke_structured_with_fallback(schema: type[BaseModel], messages: list[Any]) -> BaseModel:
    """Invoke Gemini structured output with one retry and fallback to GEMINI_FALLBACK_MODEL."""
    primary_llm = _get_llm(settings.gemini_model).with_structured_output(schema)
    try:
        return primary_llm.invoke(messages)
    except Exception as first_err:  # noqa: BLE001
        retry_messages = messages + [
            HumanMessage(
                content=(
                    f"Your previous response failed schema validation ({first_err}). "
                    "Return valid JSON matching the exact requested schema."
                )
            )
        ]
        try:
            return primary_llm.invoke(retry_messages)
        except Exception:  # noqa: BLE001
            fallback_llm = _get_llm(settings.gemini_fallback_model).with_structured_output(schema)
            return fallback_llm.invoke(retry_messages)


_ORIGINAL_INVOKE_STRUCTURED = _invoke_structured_with_fallback


_EXPLICIT_CURRENCY_RE = re.compile(
    r"(?:\b(?:USD|INR|GBP|EUR|CAD|AUD|SGD|dollars?|rupees?|pounds?|euros?)\b|[$£€₹])",
    re.IGNORECASE,
)


def _resolve_user_id(state: ScoutState) -> str:
    return (state.get("user_id") or "default_user").strip() or "default_user"


def _has_explicit_currency(text: str) -> bool:
    return bool(_EXPLICIT_CURRENCY_RE.search(text or ""))


def _save_preferred_currency(store: BaseStore | None, user_id: str, currency: str) -> None:
    if store is not None and currency:
        store.put(("preferences", user_id), "currency", {"preferred_currency": currency})


def intake_node(state: ScoutState, *, store: BaseStore | None = None) -> dict[str, Any]:
    """Copy raw hiring request into state, load saved currency preference if needed, and init defaults."""
    raw = (state.get("raw_request") or "").strip()
    user_id = _resolve_user_id(state)
    notes: list[str] = []

    explicit_state_currency = state.get("currency")
    if explicit_state_currency and str(explicit_state_currency).strip():
        currency = str(explicit_state_currency).strip().upper()
    elif _has_explicit_currency(raw):
        currency = "INR"
    elif store is not None:
        pref_item = store.get(("preferences", user_id), "currency")
        saved_ccy = (pref_item.value or {}).get("preferred_currency") if pref_item else None
        if saved_ccy:
            currency = str(saved_ccy).strip().upper()
            notes.append(
                f"Loaded preferred currency '{currency}' from LangGraph Store for user '{user_id}'."
            )
        else:
            currency = "INR"
    else:
        currency = "INR"

    return {
        "raw_request": raw,
        "user_id": user_id,
        "role": state.get("role"),
        "location": state.get("location"),
        "seniority": state.get("seniority"),
        "work_mode": state.get("work_mode"),
        "currency": currency,
        "clarifying_questions": [],
        "clarification_done": bool(state.get("clarification_done", False)),
        "fetch_attempts": int(state.get("fetch_attempts", 0)),
        "save_raw": bool(state.get("save_raw", False)),
        "raw_save_dir": state.get("raw_save_dir"),
        "output_dir": state.get("output_dir"),
        "run_notes": notes,
        "status": "intake",
    }


CLARITY_SYSTEM_PROMPT = """You are a senior talent market researcher triaging an incoming hiring request.
Determine whether the request is clear enough to search a live job board accurately.

Rules:
1. A request is CLEAR (`is_clear=True`) ONLY if BOTH:
   - The job role specifies a concrete discipline or function (e.g., "Data Analyst", "Backend Python Engineer", "DevOps Engineer"). Broad umbrella titles like "Engineer", "Developer", "Manager", or "Analyst" alone are NOT clear (`is_clear=False`).
   - The location is specific enough to target a hiring market (e.g., "Bangalore", "Austin, TX", "Remote - US", "London"). A large state or whole country alone like "Texas", "California", or "India" is NOT clear (`is_clear=False`).
2. When `is_clear=False`, generate 1 to 3 short, targeted clarifying questions asking only for the missing/ambiguous details (such as engineering specialization, target city/metro vs. remote, or seniority/currency if helpful).
3. Extract any fields already present (`extracted_role`, `extracted_location`, `extracted_seniority`, `extracted_work_mode`, `extracted_currency`).
"""


def check_clarity_node(state: ScoutState, *, store: BaseStore | None = None) -> dict[str, Any]:
    """Evaluate request ambiguity using Gemini structured output (ClarifyingDecision)."""
    if state.get("clarification_done"):
        return {"status": "clarity_checked"}

    raw_request = state.get("raw_request", "")
    messages = [
        SystemMessage(content=CLARITY_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Hiring request: {raw_request}\n"
                f"Pre-populated fields: role={state.get('role')}, location={state.get('location')}, "
                f"seniority={state.get('seniority')}, work_mode={state.get('work_mode')}, "
                f"currency={state.get('currency')}"
            )
        ),
    ]
    decision: ClarifyingDecision = _invoke_structured_with_fallback(ClarifyingDecision, messages)

    user_id = _resolve_user_id(state)
    saved_pref = store.get(("preferences", user_id), "currency") if store is not None else None
    has_saved_pref = bool(saved_pref and (saved_pref.value or {}).get("preferred_currency"))

    if decision.extracted_currency and decision.extracted_currency.strip():
        extracted_ccy = decision.extracted_currency.strip().upper()
        if _has_explicit_currency(raw_request) or not has_saved_pref:
            currency = extracted_ccy
            if _has_explicit_currency(raw_request):
                _save_preferred_currency(store, user_id, currency)
        else:
            currency = state.get("currency", "INR")
    else:
        currency = state.get("currency", "INR")

    return {
        "role": decision.extracted_role or state.get("role"),
        "location": decision.extracted_location or state.get("location"),
        "seniority": decision.extracted_seniority or state.get("seniority"),
        "work_mode": decision.extracted_work_mode or state.get("work_mode"),
        "currency": currency,
        "clarifying_questions": decision.questions if not decision.is_clear else [],
        "status": "needs_clarification" if not decision.is_clear else "clear",
    }


def route_after_clarity(state: ScoutState) -> Literal["ask_user", "plan_search"]:
    """Conditional edge: route to ask_user if questions exist and clarification is not done."""
    if not state.get("clarification_done") and state.get("clarifying_questions"):
        return "ask_user"
    return "plan_search"


def ask_user_node(state: ScoutState) -> dict[str, Any]:
    """Pause execution via LangGraph interrupt() to collect user answers.

    IMPORTANT: No side effects before interrupt() because LangGraph re-runs the entire
    node from the beginning when resumed with Command(resume=...).
    """
    questions = state.get("clarifying_questions", [])
    answers = interrupt({"questions": questions})
    return {
        "clarification_answers": answers,
        "status": "clarification_received",
    }


class ClarifiedFields(BaseModel):
    """Structured extraction of user clarification answers."""

    role: str = Field(description="Resolved job role/specialization, or original role if answer is vague.")
    location: str = Field(description="Resolved target city/region/country, or original location if vague.")
    seniority: str | None = Field(default=None, description="Resolved seniority if provided.")
    work_mode: str | None = Field(default=None, description="Resolved work mode if provided.")
    currency: str | None = Field(default=None, description="Resolved 3-letter currency code if provided.")
    is_vague_answer: bool = Field(
        default=False,
        description="True if the user gave a non-committal/vague answer like 'anywhere', 'any', 'not sure', or 'whatever'.",
    )
    vagueness_note: str | None = Field(
        default=None,
        description="Short note explaining what remained vague so it can be logged in run_notes.",
    )


def apply_answers_node(state: ScoutState, *, store: BaseStore | None = None) -> dict[str, Any]:
    """Merge user clarification answers into state, log vague answers, and mark clarification_done."""
    questions = state.get("clarifying_questions", [])
    raw_answers = state.get("clarification_answers")
    answers_text = (
        "\n".join(f"- {a}" for a in raw_answers)
        if isinstance(raw_answers, list)
        else str(raw_answers or "").strip()
    )

    notes: list[str] = []
    if questions:
        notes.append(f"Clarifying questions asked: {questions}")
    notes.append(f"Clarification answers received: {answers_text or 'None'}")

    messages = [
        SystemMessage(
            content=(
                "Merge the user's clarification answers with the initial hiring request fields. "
                "If the user gives a vague answer such as 'anywhere', 'any', 'up to you', or 'not sure', "
                "keep the best available role/location, set is_vague_answer=True, and explain briefly in vagueness_note."
            )
        ),
        HumanMessage(
            content=(
                f"Initial request: {state.get('raw_request')}\n"
                f"Initial role: {state.get('role')}\n"
                f"Initial location: {state.get('location')}\n"
                f"Questions asked: {questions}\n"
                f"User answers: {answers_text}"
            )
        ),
    ]

    try:
        resolved: ClarifiedFields = _invoke_structured_with_fallback(ClarifiedFields, messages)
        if resolved.is_vague_answer:
            notes.append(
                f"Vague clarification answer recorded: {resolved.vagueness_note or answers_text}. "
                "Proceeding with broad search defaults."
            )
        if resolved.currency and resolved.currency.strip():
            currency = resolved.currency.strip().upper()
            _save_preferred_currency(store, _resolve_user_id(state), currency)
        else:
            currency = state.get("currency", "INR")
        return {
            "role": resolved.role or state.get("role") or state.get("raw_request"),
            "location": resolved.location or state.get("location") or "Remote",
            "seniority": resolved.seniority or state.get("seniority"),
            "work_mode": resolved.work_mode or state.get("work_mode"),
            "currency": currency,
            "clarification_done": True,
            "run_notes": notes,
            "status": "clarified",
        }
    except Exception:  # noqa: BLE001
        notes.append(
            f"Clarification answer applied directly without LLM normalization: '{answers_text}'."
        )
        return {
            "role": state.get("role") or state.get("raw_request"),
            "location": state.get("location") or answers_text or "Remote",
            "clarification_done": True,
            "run_notes": notes,
            "status": "clarified",
        }


PLAN_SEARCH_SYSTEM_PROMPT = """You are a senior talent market researcher designing an Adzuna Jobs API search plan.
Given the clarified role, location, seniority, and currency, produce a SearchPlan:
- title_variants: 1 to 5 realistic job title queries ordered from exact match to closely related titles.
- location: clean target location string for Adzuna `where` parameter.
- country_code: 2-letter lowercase ISO country code supported by Adzuna (e.g., "in" for India, "us" for United States, "gb" for UK, "ca" for Canada, "au" for Australia, "sg" for Singapore, "de" for Germany, "fr" for France, "nl" for Netherlands).
- max_days_old: default 30 unless the request implies a different recency window.
- target_count: default 50.
"""


def plan_search_node(state: ScoutState) -> dict[str, Any]:
    """Generate a structured SearchPlan (title variants, country_code, recency, target_count)."""
    messages = [
        SystemMessage(content=PLAN_SEARCH_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Raw request: {state.get('raw_request')}\n"
                f"Role: {state.get('role')}\n"
                f"Location: {state.get('location')}\n"
                f"Seniority: {state.get('seniority')}\n"
                f"Work mode: {state.get('work_mode')}\n"
                f"Currency: {state.get('currency', 'INR')}"
            )
        ),
    ]
    plan: SearchPlan = _invoke_structured_with_fallback(SearchPlan, messages)
    return {
        "search_plan": plan.model_dump(),
        "status": "planned",
    }


def _extract_tool_args(tool_call: Any) -> tuple[str, dict[str, Any]]:
    if isinstance(tool_call, dict):
        return str(tool_call.get("name", "")), dict(tool_call.get("args") or {})
    return str(getattr(tool_call, "name", "")), dict(getattr(tool_call, "args", None) or {})


def fetch_node(state: ScoutState) -> dict[str, Any]:
    """Use Gemini tool calling (capped at MAX_TOOL_CALLS_PER_ROUND) to fetch Adzuna postings."""
    plan = state.get("search_plan") or {}
    variants = list(plan.get("title_variants") or [])
    if not variants:
        variants = [state.get("role") or state.get("raw_request") or "Software Engineer"]
    location = str(plan.get("location") or state.get("location") or "Remote")
    country_code = str(plan.get("country_code") or "in").strip().lower()
    max_days_old = int(plan.get("max_days_old") or 30)
    save_raw = bool(state.get("save_raw", False))

    messages = [
        SystemMessage(
            content=(
                f"Call the `search_jobs` tool to gather job postings for the search plan below. "
                f"Issue between 1 and {MAX_TOOL_CALLS_PER_ROUND} `search_jobs` calls covering the best "
                f"`title_variants` (and page=1 or page=2 if helpful). Never exceed {MAX_TOOL_CALLS_PER_ROUND} calls."
            )
        ),
        HumanMessage(
            content=(
                f"title_variants={variants}\n"
                f"location={location!r}\n"
                f"country_code={country_code!r}\n"
                f"max_days_old={max_days_old}\n"
                f"target_count={plan.get('target_count', 50)}\n"
                f"fetch_attempt={state.get('fetch_attempts', 0)}"
            )
        ),
    ]

    notes: list[str] = []
    tool_calls: list[Any] = []
    try:
        response = _get_llm(settings.gemini_model).bind_tools([search_jobs]).invoke(messages)
        tool_calls = list(getattr(response, "tool_calls", None) or [])
    except Exception as primary_err:  # noqa: BLE001
        try:
            response = (
                _get_llm(settings.gemini_fallback_model).bind_tools([search_jobs]).invoke(messages)
            )
            tool_calls = list(getattr(response, "tool_calls", None) or [])
        except Exception as fallback_err:  # noqa: BLE001
            notes.append(
                f"LLM tool selection failed ({primary_err}; fallback: {fallback_err}); using deterministic search_jobs call."
            )

    planned_calls: list[dict[str, Any]] = []
    for tc in tool_calls:
        name, args = _extract_tool_args(tc)
        if name and name != "search_jobs":
            continue
        planned_calls.append(
            {
                "query": str(args.get("query") or variants[0]),
                "location": str(args.get("location") or location),
                "max_days_old": int(args.get("max_days_old") or max_days_old),
                "page": max(1, int(args.get("page") or 1)),
                "country_code": str(args.get("country_code") or country_code).strip().lower(),
                "save_raw": save_raw,
            }
        )
        if len(planned_calls) >= MAX_TOOL_CALLS_PER_ROUND:
            break

    if not planned_calls:
        planned_calls.append(
            {
                "query": variants[0],
                "location": location,
                "max_days_old": max_days_old,
                "page": 1,
                "country_code": country_code,
                "save_raw": save_raw,
            }
        )

    raw_save_dir_val = state.get("raw_save_dir")
    save_dir_path = Path(str(raw_save_dir_val)) if raw_save_dir_val else None

    fetched_postings: list[dict[str, Any]] = []
    with use_raw_save_dir(save_dir_path):
        for call_args in planned_calls:
            try:
                result = search_jobs.invoke(call_args)
                if result.get("ok"):
                    fetched_postings.extend(result.get("postings") or [])
                else:
                    notes.append(
                        f"search_jobs error for query={call_args['query']!r}, location={call_args['location']!r}: "
                        f"{result.get('error')}"
                    )
            except Exception as exc:  # noqa: BLE001
                notes.append(
                    f"search_jobs exception for query={call_args['query']!r}, location={call_args['location']!r}: {exc}"
                )

    return {
        "postings": fetched_postings,
        "run_notes": notes,
        "status": "fetched",
    }


def dedupe_node(state: ScoutState) -> dict[str, Any]:
    """Deduplicate accumulated postings by ID and normalized (title, company, location)."""
    deduped = dedupe_postings(state.get("postings", []))
    return {
        "postings": [{"__reset__": True}, *deduped],
        "status": "deduped",
    }


def route_after_dedupe(state: ScoutState) -> Literal["broaden_search", "analyse"]:
    """Route to analyse when target count is reached or broaden retries are exhausted."""
    plan = state.get("search_plan") or {}
    required = max(5, int(plan.get("target_count", 50)))
    if len(state.get("postings", [])) >= required:
        return "analyse"
    if int(state.get("fetch_attempts", 0)) >= MAX_BROADEN_RETRIES:
        return "analyse"
    return "broaden_search"


def _broaden_location(location: str, country_code: str, attempt: int) -> str:
    loc = (location or "").strip()
    country_name = COUNTRY_NAMES.get(country_code.lower(), "India")
    if attempt == 1:
        if "," in loc:
            broader = loc.split(",", 1)[1].strip()
            if broader:
                return broader
        if loc.lower() != country_name.lower():
            return country_name
        return "Remote"
    if loc.lower() != country_name.lower():
        return country_name
    return "Remote"


def _broaden_variants(variants: list[str], role: str | None) -> list[str]:
    updated = list(variants)
    seen = {v.strip().lower() for v in updated if v.strip()}
    candidates: list[str] = []
    if updated:
        words = updated[0].strip().split()
        if len(words) >= 3:
            candidates.append(" ".join(words[1:]))
        if len(words) >= 2:
            candidates.append(" ".join(words[-2:]))
            candidates.append(words[-1])
    if role and role.strip():
        candidates.append(role.strip())

    for cand in candidates:
        if len(updated) >= 5:
            break
        key = cand.strip().lower()
        if key and key not in seen:
            updated.append(cand.strip())
            seen.add(key)
    return updated


def broaden_search_node(state: ScoutState) -> dict[str, Any]:
    """Widen recency, location, and title variants for up to MAX_BROADEN_RETRIES attempts."""
    plan = dict(state.get("search_plan") or {})
    current = int(state.get("fetch_attempts", 0))
    attempt = current + 1

    old_days = int(plan.get("max_days_old", 30))
    new_days = min(365, max(old_days + 30, 30 * (attempt + 1)))

    country_code = str(plan.get("country_code") or "in").strip().lower()
    old_location = str(plan.get("location") or state.get("location") or "Remote")
    new_location = _broaden_location(old_location, country_code, attempt)

    old_variants = list(plan.get("title_variants") or [])
    new_variants = _broaden_variants(old_variants, state.get("role"))

    plan["max_days_old"] = new_days
    plan["location"] = new_location
    plan["title_variants"] = new_variants

    note = (
        f"Broadening search (retry {attempt}/{MAX_BROADEN_RETRIES}) after collecting "
        f"{len(state.get('postings', []))} postings: max_days_old {old_days}->{new_days}, "
        f"location '{old_location}'->'{new_location}', title_variants={new_variants}."
    )
    if attempt >= MAX_BROADEN_RETRIES:
        note += f" Reached max broaden retries ({MAX_BROADEN_RETRIES})."

    return {
        "search_plan": plan,
        "fetch_attempts": attempt,
        "run_notes": [note],
        "status": "broadened",
    }


def prepare_analysis_node(state: ScoutState) -> dict[str, Any]:
    """Reset batch_extractions and log any retry shortfall before parallel extraction."""
    plan = state.get("search_plan") or {}
    required = max(5, int(plan.get("target_count", 50)))
    postings = state.get("postings", [])
    notes: list[str] = []
    if len(postings) < required and int(state.get("fetch_attempts", 0)) >= MAX_BROADEN_RETRIES:
        notes.append(
            f"Proceeding with {len(postings)} postings after exhausting "
            f"{MAX_BROADEN_RETRIES} broaden-and-refetch retries."
        )
    return {
        "batch_extractions": [{"__reset__": True}],
        "run_notes": notes,
        "status": "analysing",
    }


def route_to_batches(state: ScoutState) -> list[Send] | Literal["aggregate_analysis"]:
    """Fan out postings in chunks of 50 via LangGraph Send API, or aggregate if empty."""
    postings = state.get("postings", [])
    if not postings:
        return "aggregate_analysis"
    chunks = chunk_postings(postings)
    return [
        Send("extract_batch", {"batch_index": idx, "batch_postings": chunk})
        for idx, chunk in enumerate(chunks)
    ]


def extract_batch_node(state: dict[str, Any]) -> dict[str, Any]:
    """Extract canonical employers and skills for a single 50-posting batch."""
    batch_postings = state.get("batch_postings", [])
    results = extract_batch_entities(
        batch_postings, invoke_fn=_invoke_structured_with_fallback
    )
    return {"batch_extractions": results}


def aggregate_analysis_node(state: ScoutState) -> dict[str, Any]:
    """Run deterministic Python market analytics and append assumptions to run_notes."""
    postings = state.get("postings", [])
    extractions = state.get("batch_extractions", [])
    stats = compute_market_stats(
        postings=postings,
        extractions=extractions,
        target_currency=state.get("currency", "INR"),
    )
    return {
        "analysis_results": stats,
        "run_notes": list(stats.get("assumptions") or []),
        "status": "analysed",
    }


def write_brief_node(state: ScoutState) -> dict[str, Any]:
    """Generate grounded MarketBrief, validate numeric grounding, and export artifacts if output_dir set."""
    invoke_fn = (
        None
        if _invoke_structured_with_fallback is _ORIGINAL_INVOKE_STRUCTURED
        else _invoke_structured_with_fallback
    )
    brief, markdown_text, extra_notes = generate_market_brief(state, invoke_fn=invoke_fn)
    brief_dict = brief.model_dump(mode="json")

    output_dir = state.get("output_dir")
    if output_dir:
        out_path = Path(str(output_dir))
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / "brief.json").write_text(
            json.dumps(brief_dict, indent=2),
            encoding="utf-8",
        )
        (out_path / "brief.md").write_text(markdown_text, encoding="utf-8")

    return {
        "brief": brief_dict,
        "run_notes": extra_notes,
        "status": "completed",
    }
