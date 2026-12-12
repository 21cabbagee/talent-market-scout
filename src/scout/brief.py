"""Grounded MarketBrief generation, numeric validation, deterministic fallback, and Markdown rendering."""

import inspect
import json
import re
from typing import Any, Callable, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from scout.config import settings
from scout.schemas import (
    HiringOutlook,
    Insight,
    MarketBrief,
    Recommendations,
    RunNotes,
)
from scout.state import ScoutState

CONFIDENCE_HIGH_MIN = 30
CONFIDENCE_MEDIUM_MIN = 10

CONFIDENCE_JUSTIFICATION = (
    "Confidence thresholds: High (>= 30 postings) stabilizes skill and salary distributions "
    "against single-employer skew; Medium (10-29 postings) is directional with sample-size caveats; "
    "Low (< 10 postings) reflects thin evidence."
)

DEMAND_ONLY_CAVEAT = (
    "Methodology note: Job postings measure active employer demand, not the size or availability "
    "of the candidate supply pool."
)

STRUCTURAL_ALLOWED_NUMBERS: set[float] = {
    0.0,
    1.0,
    2.0,
    3.0,
    5.0,
    10.0,
    25.0,
    29.0,
    30.0,
    50.0,
    75.0,
    100.0,
    2000.0,
}

_NUMBER_PATTERN = re.compile(r"\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?")

BRIEF_SYSTEM_PROMPT = f"""You are a senior talent market researcher writing an executive hiring brief.
You MUST follow every grounding rule strictly:
1. Base EVERY number, percentage, salary figure, employer count, and skill count ONLY on the provided `analysis_results` JSON. NEVER invent, estimate, or extrapolate any number not present in `analysis_results`.
2. Confidence thresholds (strictly enforce per insight based on `supporting_postings`):
   - "High": >= {CONFIDENCE_HIGH_MIN} postings
   - "Medium": {CONFIDENCE_MEDIUM_MIN} to {CONFIDENCE_HIGH_MIN - 1} postings
   - "Low": < {CONFIDENCE_MEDIUM_MIN} postings
3. Choose `hiring_outlook` strictly from: "Favourable", "Competitive", or "Hard to fill", and provide a one-line `outlook_reason` citing an exact statistic from `analysis_results`.
4. Keep in mind that job postings measure employer demand, not active candidate supply — never claim candidate supply counts or unemployment rates.
5. For `recommendations.salary_band`, quote the exact P25, P75, and median annual compensation values from `analysis_results.compensation` in its reporting currency (e.g., "INR 900,000 - 1,500,000 / year (median INR 1,200,000)"), or write "Not disclosed (insufficient disclosed salary postings)" if `median_annual` is null.
6. Include `run_notes` with `postings_analysed = analysis_results["total_postings"]`, the run's questions/answers, and the assumptions from `analysis_results["assumptions"]`.
"""


def assign_confidence(posting_count: int) -> str:
    """Assign High / Medium / Low confidence based on posting sample size."""
    count = int(posting_count)
    if count >= CONFIDENCE_HIGH_MIN:
        return "High"
    if count >= CONFIDENCE_MEDIUM_MIN:
        return "Medium"
    return "Low"


def _add_number_variants(allowed: set[float], value: Any) -> None:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, (int, float)):
        num = float(value)
        allowed.add(num)
        allowed.add(float(round(num)))
        allowed.add(round(num, 1))
        allowed.add(round(num, 2))


def _extract_numbers_from_text(text: str) -> list[float]:
    values: list[float] = []
    for token in _NUMBER_PATTERN.findall(text or ""):
        cleaned = token.replace(",", "")
        try:
            values.append(float(cleaned))
        except ValueError:
            continue
    return values


def extract_allowed_numbers(stats: dict[str, Any], questions_count: int = 0) -> set[float]:
    """Collect all allowed numeric values from analysis_results plus structural constants."""
    allowed = set(STRUCTURAL_ALLOWED_NUMBERS)
    _add_number_variants(allowed, questions_count)

    _add_number_variants(allowed, stats.get("total_postings"))
    _add_number_variants(allowed, stats.get("median_age_days"))

    for emp in stats.get("top_employers") or []:
        _add_number_variants(allowed, emp.get("count"))

    comp = stats.get("compensation") or {}
    for key in (
        "disclosed_count",
        "disclosure_rate_pct",
        "median_annual",
        "p25_annual",
        "p75_annual",
    ):
        _add_number_variants(allowed, comp.get(key))

    for skill in stats.get("top_skills") or []:
        _add_number_variants(allowed, skill.get("count"))
        _add_number_variants(allowed, skill.get("share_pct"))

    for note in stats.get("assumptions") or []:
        for num in _extract_numbers_from_text(str(note)):
            _add_number_variants(allowed, num)

    return allowed


def validate_brief_numbers(
    markdown_text: str,
    stats: dict[str, Any],
    extra_allowed_numbers: Optional[set[float]] = None,
) -> tuple[bool, list[float]]:
    """Verify every numeric token in rendered Markdown is grounded in analysis_results."""
    allowed = extract_allowed_numbers(stats)
    if extra_allowed_numbers:
        allowed.update(extra_allowed_numbers)

    ungrounded: list[float] = []
    for num in _extract_numbers_from_text(markdown_text):
        if any(abs(num - target) <= 0.05 for target in allowed):
            continue
        if num not in ungrounded:
            ungrounded.append(num)

    return len(ungrounded) == 0, ungrounded


def render_brief_markdown(brief: MarketBrief) -> str:
    """Deterministically format a MarketBrief model into structured Markdown."""
    lines: list[str] = [
        f"# Talent Market Brief: {brief.role} ({brief.location})",
        "",
        "## Summary",
        brief.summary.strip(),
        "",
        "## Key Insights",
    ]

    for insight in brief.insights:
        lines.append(
            f"- **[{insight.confidence}] ({insight.supporting_postings} postings):** {insight.finding.strip()}"
        )

    skills_str = (
        ", ".join(brief.recommendations.top_skills_to_lead_with)
        if brief.recommendations.top_skills_to_lead_with
        else "None identified"
    )
    lines.extend(
        [
            "",
            "## Recommendations",
            f"- **Suggested Job Title:** {brief.recommendations.suggested_job_title}",
            f"- **Target Salary Band:** {brief.recommendations.salary_band}",
            f"- **Top Skills to Lead With:** {skills_str}",
            "",
            "## Hiring Outlook",
            f"- **Outlook:** {brief.hiring_outlook.value}",
            f"- **Reason:** {brief.outlook_reason.strip()}",
            f"- *{DEMAND_ONLY_CAVEAT}*",
            "",
            "## Run Notes",
            f"- **Postings Analysed:** {brief.run_notes.postings_analysed}",
        ]
    )

    if brief.run_notes.questions_asked:
        lines.append("- **Clarifying Questions Asked:**")
        for q in brief.run_notes.questions_asked:
            lines.append(f"  - {q}")
    else:
        lines.append("- **Clarifying Questions Asked:** None")

    if brief.run_notes.answers_given:
        lines.append("- **Clarification Answers Given:**")
        for a in brief.run_notes.answers_given:
            lines.append(f"  - {a}")
    else:
        lines.append("- **Clarification Answers Given:** None")

    lines.append("- **Assumptions & Methodology:**")
    if brief.run_notes.assumptions_made:
        for assumption in brief.run_notes.assumptions_made:
            lines.append(f"  - {assumption}")
    else:
        lines.append(f"  - {CONFIDENCE_JUSTIFICATION}")

    lines.append("")
    return "\n".join(lines)


def _format_answers_list(raw_answers: Any) -> list[str]:
    if raw_answers is None:
        return []
    if isinstance(raw_answers, list):
        return [str(a).strip() for a in raw_answers if str(a).strip()]
    text = str(raw_answers).strip()
    return [text] if text else []


def _format_currency_amount(amount: float) -> str:
    if float(amount).is_integer():
        return f"{int(round(amount)):,}"
    return f"{amount:,.2f}"


def build_fallback_brief(state: ScoutState, stats: dict[str, Any]) -> MarketBrief:
    """Build a strictly grounded MarketBrief deterministically in Python from stats."""
    role = str(state.get("role") or state.get("raw_request") or "Target Role").strip()
    location = str(state.get("location") or "Target Market").strip()
    total = int(stats.get("total_postings") or 0)
    median_age = stats.get("median_age_days")
    comp = stats.get("compensation") or {}
    top_skills = stats.get("top_skills") or []
    top_employers = stats.get("top_employers") or []
    confidence = assign_confidence(total)

    if total == 0:
        summary = (
            f"No active {role} postings were returned in {location} across the configured search "
            f"windows. Broaden role keywords or geographic scope before launching outreach."
        )
        insights = [
            Insight(
                finding=f"0 active postings matched {role} in {location}.",
                confidence="Low",
                supporting_postings=0,
            )
        ]
        outlook = HiringOutlook.HARD_TO_FILL
        outlook_reason = f"0 active postings matched {role} in {location}."
        salary_band = "Not disclosed (0 matching postings)"
        lead_skills: list[str] = []
    else:
        age_phrase = (
            f" with a median posting age of {median_age} days"
            if median_age is not None
            else ""
        )
        summary = (
            f"Analysis of {total} active {role} postings in {location} shows ongoing employer "
            f"demand{age_phrase}. Compensation is disclosed in {comp.get('disclosed_count', 0)} "
            f"postings ({comp.get('disclosure_rate_pct', 0.0)}% disclosure rate)."
        )

        insights = [
            Insight(
                finding=(
                    f"Captured {total} active postings for {role} in {location}{age_phrase}."
                ),
                confidence=confidence,
                supporting_postings=total,
            )
        ]

        if top_skills:
            lead = top_skills[0]
            insights.append(
                Insight(
                    finding=(
                        f"{lead['skill']} is the most requested skill, appearing in "
                        f"{lead['count']} of {total} postings ({lead['share_pct']}%)."
                    ),
                    confidence=assign_confidence(int(lead["count"])),
                    supporting_postings=int(lead["count"]),
                )
            )

        if top_employers:
            top_emp = top_employers[0]
            insights.append(
                Insight(
                    finding=(
                        f"{top_emp['employer']} leads active demand with "
                        f"{top_emp['count']} postings."
                    ),
                    confidence=assign_confidence(int(top_emp["count"])),
                    supporting_postings=int(top_emp["count"]),
                )
            )

        disclosed_count = int(comp.get("disclosed_count") or 0)
        currency = str(comp.get("currency") or state.get("currency") or "INR")
        if disclosed_count > 0 and comp.get("p25_annual") is not None and comp.get("p75_annual") is not None:
            p25_str = _format_currency_amount(float(comp["p25_annual"]))
            p75_str = _format_currency_amount(float(comp["p75_annual"]))
            med_str = _format_currency_amount(float(comp["median_annual"]))
            salary_band = f"{currency} {p25_str} - {p75_str} / year (median {currency} {med_str})"
            insights.append(
                Insight(
                    finding=(
                        f"Disclosed annual compensation spans {currency} {p25_str} (P25) to "
                        f"{currency} {p75_str} (P75), with median {currency} {med_str}."
                    ),
                    confidence=assign_confidence(disclosed_count),
                    supporting_postings=disclosed_count,
                )
            )
        else:
            salary_band = "Not disclosed (insufficient non-predicted salary postings)"

        if total >= CONFIDENCE_HIGH_MIN:
            outlook = HiringOutlook.COMPETITIVE
        elif total >= CONFIDENCE_MEDIUM_MIN:
            outlook = HiringOutlook.FAVOURABLE
        else:
            outlook = HiringOutlook.HARD_TO_FILL
        outlook_reason = f"{total} active postings observed in {location} ({comp.get('disclosure_rate_pct', 0.0)}% salary disclosure)."
        lead_skills = [item["skill"] for item in top_skills[:5]]

    assumptions = list(stats.get("assumptions") or [])
    if CONFIDENCE_JUSTIFICATION not in assumptions:
        assumptions.append(CONFIDENCE_JUSTIFICATION)

    return MarketBrief(
        role=role,
        location=location,
        summary=summary,
        insights=insights,
        recommendations=Recommendations(
            suggested_job_title=role,
            salary_band=salary_band,
            top_skills_to_lead_with=lead_skills,
        ),
        hiring_outlook=outlook,
        outlook_reason=outlook_reason,
        run_notes=RunNotes(
            questions_asked=list(state.get("clarifying_questions") or []),
            answers_given=_format_answers_list(state.get("clarification_answers")),
            postings_analysed=total,
            assumptions_made=assumptions,
        ),
    )


def _invoke_for_model(
    model_name: str,
    schema: type[BaseModel],
    messages: list[Any],
    invoke_fn: Optional[Callable[..., Any]] = None,
) -> BaseModel:
    if invoke_fn is not None:
        sig = inspect.signature(invoke_fn)
        if len(sig.parameters) >= 3:
            return invoke_fn(model_name, schema, messages)
        return invoke_fn(schema, messages)

    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=settings.google_api_key,
        temperature=0.0,
    ).with_structured_output(schema)
    return llm.invoke(messages)


def _ensure_assumptions(brief: MarketBrief, stats: dict[str, Any]) -> MarketBrief:
    assumptions = list(brief.run_notes.assumptions_made or [])
    for item in stats.get("assumptions") or []:
        if item not in assumptions:
            assumptions.append(item)
    if CONFIDENCE_JUSTIFICATION not in assumptions:
        assumptions.append(CONFIDENCE_JUSTIFICATION)
    brief.run_notes.assumptions_made = assumptions
    brief.run_notes.postings_analysed = int(stats.get("total_postings") or 0)
    return brief


def generate_market_brief(
    state: ScoutState,
    invoke_fn: Optional[Callable[..., Any]] = None,
) -> tuple[MarketBrief, str, list[str]]:
    """Generate and validate MarketBrief via Gemini with retry, model fallback, and template fallback."""
    stats = state.get("analysis_results") or {}
    role = str(state.get("role") or state.get("raw_request") or "Target Role")
    location = str(state.get("location") or "Target Market")
    questions = list(state.get("clarifying_questions") or [])
    answers = _format_answers_list(state.get("clarification_answers"))

    extra_allowed: set[float] = set()
    for text in [*questions, *answers]:
        for num in _extract_numbers_from_text(text):
            _add_number_variants(extra_allowed, num)

    payload = {
        "role": role,
        "location": location,
        "target_currency": state.get("currency", "INR"),
        "clarifying_questions": questions,
        "clarification_answers": answers,
        "analysis_results": stats,
    }
    base_messages = [
        SystemMessage(content=BRIEF_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                "Write a MarketBrief strictly grounded in the following computed analysis_results:\n"
                f"{json.dumps(payload, indent=2)}"
            )
        ),
    ]

    extra_notes: list[str] = []
    last_error = "Unknown brief generation failure"
    attempts: list[tuple[str, list[Any]]] = [(settings.gemini_model, base_messages)]

    def _try_candidate(model_name: str, msgs: list[Any]) -> Optional[tuple[MarketBrief, str]]:
        nonlocal last_error
        try:
            raw_brief = _invoke_for_model(model_name, MarketBrief, msgs, invoke_fn=invoke_fn)
            brief = (
                raw_brief
                if isinstance(raw_brief, MarketBrief)
                else MarketBrief.model_validate(raw_brief)
            )
            brief = _ensure_assumptions(brief, stats)
            md = render_brief_markdown(brief)
            is_valid, ungrounded = validate_brief_numbers(
                md, stats, extra_allowed_numbers=extra_allowed
            )
            if not is_valid:
                last_error = (
                    f"Numeric grounding failed on {model_name}; ungrounded numbers not in "
                    f"analysis_results: {ungrounded}"
                )
                return None
            return brief, md
        except Exception as exc:  # noqa: BLE001
            last_error = f"Brief generation error on {model_name}: {exc}"
            return None

    # Attempt 1: primary model
    result = _try_candidate(*attempts[0])
    if result is not None:
        return result[0], result[1], extra_notes

    # Attempt 2: retry once on primary model with specific validation/number feedback
    retry_messages = base_messages + [
        HumanMessage(
            content=(
                f"Your previous draft was rejected: {last_error}. "
                "Regenerate the MarketBrief using ONLY exact numbers from analysis_results."
            )
        )
    ]
    result = _try_candidate(settings.gemini_model, retry_messages)
    if result is not None:
        extra_notes.append("MarketBrief succeeded on primary-model retry after grounding feedback.")
        return result[0], result[1], extra_notes

    # Attempt 3: fallback model
    result = _try_candidate(settings.gemini_fallback_model, retry_messages)
    if result is not None:
        extra_notes.append(
            f"MarketBrief fell back to {settings.gemini_fallback_model} after primary model failures."
        )
        return result[0], result[1], extra_notes

    # Attempt 4: deterministic Python template fallback
    fallback_brief = build_fallback_brief(state, stats)
    fallback_md = render_brief_markdown(fallback_brief)
    extra_notes.append(
        f"Used deterministic Python fallback brief because LLM generation failed validation ({last_error})."
    )
    return fallback_brief, fallback_md, extra_notes
