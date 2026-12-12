"""LangGraph nodes and routing functions for the Talent Market Scout Agent."""

from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from scout.config import settings
from scout.schemas import ClarifyingDecision
from scout.state import ScoutState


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


def intake_node(state: ScoutState) -> dict[str, Any]:
    """Copy raw hiring request into state and initialize clean run defaults."""
    raw = (state.get("raw_request") or "").strip()
    currency = (state.get("currency") or "INR").strip().upper()
    return {
        "raw_request": raw,
        "role": state.get("role"),
        "location": state.get("location"),
        "seniority": state.get("seniority"),
        "work_mode": state.get("work_mode"),
        "currency": currency,
        "clarifying_questions": [],
        "clarification_done": bool(state.get("clarification_done", False)),
        "fetch_attempts": int(state.get("fetch_attempts", 0)),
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


def check_clarity_node(state: ScoutState) -> dict[str, Any]:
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

    currency = (
        decision.extracted_currency.strip().upper()
        if decision.extracted_currency
        else state.get("currency", "INR")
    )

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


def apply_answers_node(state: ScoutState) -> dict[str, Any]:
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
        currency = (
            resolved.currency.strip().upper()
            if resolved.currency
            else state.get("currency", "INR")
        )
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


def plan_search_stub_node(state: ScoutState) -> dict[str, Any]:
    """Phase 3 placeholder for plan_search before Phase 4 implements full planning and fetching."""
    return {
        "search_plan": {
            "title_variants": [state.get("role") or state.get("raw_request") or "Software Engineer"],
            "location": state.get("location") or "Remote",
            "max_days_old": 30,
            "target_count": 50,
        },
        "status": "planned_stub",
    }
