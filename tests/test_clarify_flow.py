"""Tests for Phase 3 LangGraph clarify-or-skip routing, interrupt(), and Command(resume=...)."""

import pytest
from langgraph.types import Command

import scout.nodes as nodes_mod
import scout.tools as tools_mod
from scout.graph import build_graph
from scout.nodes import ClarifiedFields
from scout.schemas import (
    BatchExtraction,
    ClarifyingDecision,
    HiringOutlook,
    Insight,
    MarketBrief,
    Recommendations,
    RunNotes,
    SearchPlan,
)


def _grounded_brief(role: str, location: str, count: int = 5) -> MarketBrief:
    return MarketBrief(
        role=role,
        location=location,
        summary=f"Observed {count} active {role} postings in {location}.",
        insights=[
            Insight(
                finding=f"Captured {count} active postings for {role} in {location}.",
                confidence="Low",
                supporting_postings=count,
            )
        ],
        recommendations=Recommendations(
            suggested_job_title=role,
            salary_band="Not disclosed",
            top_skills_to_lead_with=[],
        ),
        hiring_outlook=HiringOutlook.HARD_TO_FILL,
        outlook_reason=f"{count} active postings found in {location}.",
        run_notes=RunNotes(postings_analysed=count, assumptions_made=[]),
    )


class _FakeToolLLM:
    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        class _Resp:
            tool_calls = []

        return _Resp()


@pytest.fixture(autouse=True)
def _mock_fetch_dependencies(monkeypatch):
    monkeypatch.setattr(nodes_mod, "_get_llm", lambda *args, **kwargs: _FakeToolLLM())
    monkeypatch.setattr(
        tools_mod,
        "fetch_adzuna_jobs",
        lambda **kwargs: {
            "ok": True,
            "postings": [
                {
                    "id": f"stub-{i}",
                    "title": kwargs.get("query", "Role"),
                    "company": f"Co {i}",
                    "location": kwargs.get("location", "Remote"),
                    "description": "Test posting",
                    "salary_is_predicted": False,
                    "currency": "INR",
                    "salary_period": "unknown",
                }
                for i in range(5)
            ],
            "total_available": 5,
            "error": None,
        },
    )


def _get_interrupt_payload(graph, config, invoke_result):
    """Extract interrupt payload from graph state (LangGraph 0.3.x) or invoke result."""
    if "__interrupt__" in invoke_result and invoke_result["__interrupt__"]:
        return invoke_result["__interrupt__"][0].value
    snapshot = graph.get_state(config)
    for task in snapshot.tasks:
        if task.interrupts:
            return task.interrupts[0].value
    return None


def test_clear_request_skips_pause(monkeypatch):
    def fake_structured(schema, messages):
        if schema is ClarifyingDecision:
            return ClarifyingDecision(
                is_clear=True,
                extracted_role="Data Analyst",
                extracted_location="Bangalore",
                extracted_currency="INR",
                questions=[],
            )
        if schema is SearchPlan:
            return SearchPlan(
                title_variants=["Data Analyst"],
                location="Bangalore",
                country_code="in",
                max_days_old=30,
                target_count=5,
            )
        if schema is BatchExtraction:
            return BatchExtraction(extractions=[])
        if schema is MarketBrief:
            return _grounded_brief("Data Analyst", "Bangalore", 5)
        raise AssertionError(f"Unexpected schema {schema}")

    monkeypatch.setattr(nodes_mod, "_invoke_structured_with_fallback", fake_structured)
    graph = build_graph()
    config = {"configurable": {"thread_id": "test-clear-1"}}

    result = graph.invoke({"raw_request": "Data Analyst, Bangalore"}, config=config)

    assert _get_interrupt_payload(graph, config, result) is None
    assert graph.get_state(config).next == ()
    assert result["role"] == "Data Analyst"
    assert result["location"] == "Bangalore"
    assert result["clarifying_questions"] == []
    assert result["status"] == "completed"


def test_ambiguous_request_pauses_and_resumes_with_command(monkeypatch):
    def fake_structured(schema, messages):
        if schema is ClarifyingDecision:
            return ClarifyingDecision(
                is_clear=False,
                extracted_role="Engineer",
                extracted_location="Texas",
                questions=[
                    "What engineering discipline are you hiring for (e.g., Backend Software, Data, DevOps, Mechanical)?",
                    "Which city in Texas (e.g., Austin, Dallas, Houston) or is it statewide/remote?",
                ],
            )
        if schema is ClarifiedFields:
            return ClarifiedFields(
                role="Backend Software Engineer",
                location="Austin, Texas",
                seniority="Senior",
                currency="USD",
                is_vague_answer=False,
            )
        if schema is SearchPlan:
            return SearchPlan(
                title_variants=["Backend Software Engineer"],
                location="Austin, Texas",
                country_code="us",
                max_days_old=30,
                target_count=5,
            )
        if schema is BatchExtraction:
            return BatchExtraction(extractions=[])
        if schema is MarketBrief:
            return _grounded_brief("Backend Software Engineer", "Austin, Texas", 5)
        raise AssertionError(f"Unexpected schema {schema}")

    monkeypatch.setattr(nodes_mod, "_invoke_structured_with_fallback", fake_structured)
    graph = build_graph()
    config = {"configurable": {"thread_id": "test-ambig-1"}}

    first_out = graph.invoke({"raw_request": "Engineer, Texas"}, config=config)

    interrupt_payload = _get_interrupt_payload(graph, config, first_out)
    assert interrupt_payload is not None
    assert len(interrupt_payload["questions"]) == 2
    assert graph.get_state(config).next == ("ask_user",)

    resumed_out = graph.invoke(
        Command(resume="Senior Backend Software Engineer in Austin, Texas, paid in USD"),
        config=config,
    )

    assert _get_interrupt_payload(graph, config, resumed_out) is None
    assert graph.get_state(config).next == ()
    assert resumed_out["clarification_done"] is True
    assert resumed_out["role"] == "Backend Software Engineer"
    assert resumed_out["location"] == "Austin, Texas"
    assert resumed_out["currency"] == "USD"
    assert resumed_out["status"] == "completed"
    assert any("Clarification answers received" in note for note in resumed_out["run_notes"])


def test_vague_answer_is_logged_and_does_not_re_ask(monkeypatch):
    def fake_structured(schema, messages):
        if schema is ClarifyingDecision:
            return ClarifyingDecision(
                is_clear=False,
                extracted_role="Engineer",
                extracted_location="Texas",
                questions=["Which engineering specialty and city in Texas?"],
            )
        if schema is ClarifiedFields:
            return ClarifiedFields(
                role="Software Engineer",
                location="Texas",
                is_vague_answer=True,
                vagueness_note="User answered 'anywhere' without specifying a city or specialty.",
            )
        if schema is SearchPlan:
            return SearchPlan(
                title_variants=["Software Engineer"],
                location="Texas",
                country_code="us",
                max_days_old=30,
                target_count=5,
            )
        if schema is BatchExtraction:
            return BatchExtraction(extractions=[])
        if schema is MarketBrief:
            return _grounded_brief("Software Engineer", "Texas", 5)
        raise AssertionError(f"Unexpected schema {schema}")

    monkeypatch.setattr(nodes_mod, "_invoke_structured_with_fallback", fake_structured)
    graph = build_graph()
    config = {"configurable": {"thread_id": "test-vague-1"}}

    first_out = graph.invoke({"raw_request": "Engineer, Texas"}, config=config)
    assert _get_interrupt_payload(graph, config, first_out) is not None
    assert graph.get_state(config).next == ("ask_user",)

    resumed_out = graph.invoke(Command(resume="anywhere"), config=config)
    assert _get_interrupt_payload(graph, config, resumed_out) is None
    assert graph.get_state(config).next == ()
    assert resumed_out["clarification_done"] is True
    assert any("Vague clarification answer recorded" in note for note in resumed_out["run_notes"])
