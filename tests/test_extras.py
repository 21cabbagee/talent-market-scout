"""Tests for Phase 9 extras: LangGraph Store cross-run currency memory and Streamlit app import."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

from langgraph.store.memory import InMemoryStore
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
    PostingExtraction,
    Recommendations,
    RunNotes,
    SearchPlan,
)


class _FakeToolLLM:
    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return SimpleNamespace(tool_calls=[])


def test_cross_run_currency_memory_with_in_memory_store(monkeypatch) -> None:
    def fake_structured(schema, messages):
        content = messages[1].content
        if schema is ClarifyingDecision:
            if "paid in USD" in content:
                return ClarifyingDecision(
                    is_clear=True,
                    extracted_role="Data Engineer",
                    extracted_location="Austin, Texas",
                    extracted_currency="USD",
                )
            return ClarifyingDecision(
                is_clear=True,
                extracted_role="Data Analyst",
                extracted_location="Bangalore",
                extracted_currency=None,
            )
        if schema is SearchPlan:
            return SearchPlan(
                title_variants=["Data Engineer"],
                location="Austin, Texas",
                country_code="us",
                max_days_old=30,
                target_count=5,
            )
        if schema is BatchExtraction:
            return BatchExtraction(
                extractions=[
                    PostingExtraction(
                        posting_id=f"p-{i}",
                        canonical_employer=f"Co {i}",
                        skills=["Python", "SQL"],
                    )
                    for i in range(5)
                ]
            )
        if schema is MarketBrief:
            return MarketBrief(
                role="Role",
                location="Location",
                summary="Observed 5 active postings in target market.",
                insights=[
                    Insight(
                        finding="5 active postings found.",
                        confidence="Low",
                        supporting_postings=5,
                    )
                ],
                recommendations=Recommendations(
                    suggested_job_title="Role",
                    salary_band="Not disclosed",
                    top_skills_to_lead_with=["Python", "SQL"],
                ),
                hiring_outlook=HiringOutlook.HARD_TO_FILL,
                outlook_reason="5 active postings found.",
                run_notes=RunNotes(postings_analysed=5),
            )
        raise AssertionError(f"Unexpected schema: {schema}")

    monkeypatch.setattr(nodes_mod, "_invoke_structured_with_fallback", fake_structured)
    monkeypatch.setattr(nodes_mod, "_get_llm", lambda *args, **kwargs: _FakeToolLLM())
    monkeypatch.setattr(
        tools_mod,
        "fetch_adzuna_jobs",
        lambda **kwargs: {
            "ok": True,
            "postings": [
                {
                    "id": f"p-{i}",
                    "title": kwargs.get("query", "Role"),
                    "company": f"Co {i}",
                    "location": kwargs.get("location", "Remote"),
                    "description": "Python and SQL",
                    "salary_is_predicted": False,
                    "currency": "USD",
                    "salary_period": "unknown",
                }
                for i in range(5)
            ],
            "total_available": 5,
            "error": None,
        },
    )

    shared_store = InMemoryStore()
    graph = build_graph(store=shared_store)

    # Run 1: User explicitly states USD on thread-1
    run1 = graph.invoke(
        {"raw_request": "Data Engineer, Austin, paid in USD", "user_id": "alice"},
        config={"configurable": {"thread_id": "store-thread-1"}},
    )
    assert run1["currency"] == "USD"
    saved = shared_store.get(("preferences", "alice"), "currency")
    assert saved is not None
    assert saved.value == {"preferred_currency": "USD"}

    # Run 2: New thread omits currency; inherits USD from Store
    run2 = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore", "user_id": "alice"},
        config={"configurable": {"thread_id": "store-thread-2"}},
    )
    assert run2["currency"] == "USD"
    assert run2["analysis_results"]["compensation"]["currency"] == "USD"
    assert any(
        "Loaded preferred currency 'USD' from LangGraph Store for user 'alice'." in note
        for note in run2["run_notes"]
    )


def test_cross_run_currency_saved_from_clarify_answers(monkeypatch) -> None:
    def fake_structured(schema, messages):
        content = messages[1].content
        if schema is ClarifyingDecision:
            if "Engineer, Texas" in content:
                return ClarifyingDecision(
                    is_clear=False,
                    extracted_role="Engineer",
                    extracted_location="Texas",
                    questions=["Which engineering discipline and city?"],
                )
            return ClarifyingDecision(
                is_clear=True,
                extracted_role="Product Analyst",
                extracted_location="Mumbai",
                extracted_currency="INR",  # Should NOT override saved GBP when no currency in raw_request
            )
        if schema is ClarifiedFields:
            return ClarifiedFields(
                role="Backend Software Engineer",
                location="Austin, Texas",
                currency="GBP",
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
            return MarketBrief(
                role="Role",
                location="Location",
                summary="Observed 5 active postings in target market.",
                insights=[
                    Insight(
                        finding="5 active postings found.",
                        confidence="Low",
                        supporting_postings=5,
                    )
                ],
                recommendations=Recommendations(
                    suggested_job_title="Role",
                    salary_band="Not disclosed",
                    top_skills_to_lead_with=[],
                ),
                hiring_outlook=HiringOutlook.HARD_TO_FILL,
                outlook_reason="5 active postings found.",
                run_notes=RunNotes(postings_analysed=5),
            )
        raise AssertionError(f"Unexpected schema: {schema}")

    monkeypatch.setattr(nodes_mod, "_invoke_structured_with_fallback", fake_structured)
    monkeypatch.setattr(nodes_mod, "_get_llm", lambda *args, **kwargs: _FakeToolLLM())
    monkeypatch.setattr(
        tools_mod,
        "fetch_adzuna_jobs",
        lambda **kwargs: {
            "ok": True,
            "postings": [
                {
                    "id": f"gbp-{i}",
                    "title": kwargs.get("query", "Role"),
                    "company": f"Co {i}",
                    "location": kwargs.get("location", "Remote"),
                    "description": "Python",
                    "salary_is_predicted": False,
                    "currency": "GBP",
                    "salary_period": "unknown",
                }
                for i in range(5)
            ],
            "total_available": 5,
            "error": None,
        },
    )

    shared_store = InMemoryStore()
    graph = build_graph(store=shared_store)

    cfg1 = {"configurable": {"thread_id": "store-clarify-1"}}
    graph.invoke({"raw_request": "Engineer, Texas", "user_id": "bob"}, config=cfg1)
    run1 = graph.invoke(
        Command(resume="Backend Software Engineer in Austin, Texas, paid in GBP"),
        config=cfg1,
    )
    assert run1["currency"] == "GBP"

    run2 = graph.invoke(
        {"raw_request": "Product Analyst, Mumbai", "user_id": "bob"},
        config={"configurable": {"thread_id": "store-clarify-2"}},
    )
    assert run2["currency"] == "GBP"
    assert any(
        "Loaded preferred currency 'GBP' from LangGraph Store for user 'bob'." in note
        for note in run2["run_notes"]
    )


def test_streamlit_app_imports_cleanly(monkeypatch) -> None:
    import os

    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)
    app_module = importlib.import_module("app")
    assert hasattr(app_module, "main")
    assert callable(app_module.main)

    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)
    monkeypatch.setattr(
        app_module.st,
        "secrets",
        {
            "GOOGLE_API_KEY": "secret-google-key",
            "ADZUNA_APP_ID": "secret-adzuna-id",
            "ADZUNA_APP_KEY": "secret-adzuna-key",
        },
    )
    app_module._load_streamlit_secrets()
    assert os.environ["GOOGLE_API_KEY"] == "secret-google-key"
    assert os.environ["ADZUNA_APP_ID"] == "secret-adzuna-id"
    assert os.environ["ADZUNA_APP_KEY"] == "secret-adzuna-key"
