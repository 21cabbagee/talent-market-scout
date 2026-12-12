"""Tests for Phase 4 search planning, tool-bound fetching, deduplication, and broaden retries."""

from types import SimpleNamespace

import scout.graph as graph_mod
import scout.nodes as nodes_mod
import scout.tools as tools_mod
from scout.graph import build_graph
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


def _grounded_brief(role: str, location: str, count: int) -> MarketBrief:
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
            salary_band="INR 800,000 - 1,200,000 / year",
            top_skills_to_lead_with=[],
        ),
        hiring_outlook=HiringOutlook.HARD_TO_FILL,
        outlook_reason=f"{count} active postings found in {location}.",
        run_notes=RunNotes(postings_analysed=count, assumptions_made=[]),
    )


def _make_posting(job_id: str, title: str = "Data Analyst", company: str = "Acme", location: str = "Bangalore") -> dict:
    return {
        "id": job_id,
        "title": title,
        "company": company,
        "location": location,
        "created": "2026-12-01T10:00:00Z",
        "description": "SQL and Python.",
        "salary_min": 800000.0,
        "salary_max": 1200000.0,
        "salary_is_predicted": False,
        "currency": "INR",
        "salary_period": "year",
        "redirect_url": f"https://www.adzuna.in/details/{job_id}",
    }


def test_normal_fetch_and_dedupe_reaches_target_first_pass(monkeypatch):
    def fake_structured(schema, messages):
        if schema is ClarifyingDecision:
            return ClarifyingDecision(
                is_clear=True,
                extracted_role="Data Analyst",
                extracted_location="Bangalore",
                extracted_currency="INR",
            )
        if schema is SearchPlan:
            return SearchPlan(
                title_variants=["Data Analyst", "BI Analyst"],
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

    class FakeLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            return SimpleNamespace(
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {"query": "Data Analyst", "location": "Bangalore", "page": 1},
                    },
                    {
                        "name": "search_jobs",
                        "args": {"query": "BI Analyst", "location": "Bangalore", "page": 1},
                    },
                ]
            )

    recorded_calls: list[dict] = []

    def fake_fetch_adzuna(**kwargs):
        recorded_calls.append(kwargs)
        if kwargs["query"] == "Data Analyst":
            return {
                "ok": True,
                "postings": [
                    _make_posting("1", "Data Analyst", "Co A"),
                    _make_posting("2", "Data Analyst", "Co B"),
                    _make_posting("3", "Data Analyst", "Co C"),
                ],
                "total_available": 3,
                "error": None,
            }
        # Include duplicate ID "1" and duplicate (title, company, location) for "2"
        return {
            "ok": True,
            "postings": [
                _make_posting("1", "Data Analyst", "Co A"),
                _make_posting("99", "Data Analyst", "Co B", "Bangalore"),
                _make_posting("4", "BI Analyst", "Co D"),
                _make_posting("5", "BI Analyst", "Co E"),
            ],
            "total_available": 4,
            "error": None,
        }

    monkeypatch.setattr(nodes_mod, "_invoke_structured_with_fallback", fake_structured)
    monkeypatch.setattr(nodes_mod, "_get_llm", lambda *args, **kwargs: FakeLLM())
    monkeypatch.setattr(tools_mod, "fetch_adzuna_jobs", fake_fetch_adzuna)

    graph = build_graph()
    result = graph.invoke(
        {"raw_request": "Data Analyst, Bangalore", "save_raw": True},
        config={"configurable": {"thread_id": "phase4-normal-1"}},
    )

    assert result["fetch_attempts"] == 0
    assert result["status"] == "completed"
    assert len(result["postings"]) == 5
    assert [p["id"] for p in result["postings"]] == ["1", "2", "3", "4", "5"]
    assert len(recorded_calls) == 2
    assert all(call["save_raw"] is True for call in recorded_calls)


def test_niche_request_caps_tool_calls_and_broaden_retries(monkeypatch):
    def fake_structured(schema, messages):
        if schema is ClarifyingDecision:
            return ClarifyingDecision(
                is_clear=True,
                extracted_role="Quantum Cryptography Specialist",
                extracted_location="Mysore, Karnataka",
                extracted_currency="INR",
            )
        if schema is SearchPlan:
            return SearchPlan(
                title_variants=["Quantum Cryptography Specialist"],
                location="Mysore, Karnataka",
                country_code="in",
                max_days_old=30,
                target_count=50,
            )
        if schema is BatchExtraction:
            return BatchExtraction(extractions=[])
        if schema is MarketBrief:
            return _grounded_brief("Quantum Cryptography Specialist", "India", 6)
        raise AssertionError(f"Unexpected schema {schema}")

    class OverEagerLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            # Emit 6 tool calls to verify MAX_TOOL_CALLS_PER_ROUND == 4 cap
            return SimpleNamespace(
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {"query": "Quantum Cryptography Specialist", "page": i},
                    }
                    for i in range(1, 7)
                ]
            )

    round_snapshots: list[tuple[int, int, str]] = []
    calls_per_round: list[int] = []
    current_round_calls = {"count": 0}
    posting_counter = {"n": 0}

    orig_fetch = nodes_mod.fetch_node

    def wrapped_fetch(state):
        current_round_calls["count"] = 0
        plan = state["search_plan"]
        round_snapshots.append((state["fetch_attempts"], plan["max_days_old"], plan["location"]))
        out = orig_fetch(state)
        calls_per_round.append(current_round_calls["count"])
        return out

    def fake_fetch_adzuna(**kwargs):
        current_round_calls["count"] += 1
        # Only return 2 unique postings on the first call of each round (total 6 <= 50)
        if current_round_calls["count"] == 1:
            p1 = posting_counter["n"] + 1
            p2 = posting_counter["n"] + 2
            posting_counter["n"] += 2
            return {
                "ok": True,
                "postings": [
                    _make_posting(str(p1), f"Quantum Role {p1}", f"Lab {p1}", kwargs["location"]),
                    _make_posting(str(p2), f"Quantum Role {p2}", f"Lab {p2}", kwargs["location"]),
                ],
                "total_available": 2,
                "error": None,
            }
        return {"ok": True, "postings": [], "total_available": 0, "error": None}

    monkeypatch.setattr(nodes_mod, "_invoke_structured_with_fallback", fake_structured)
    monkeypatch.setattr(nodes_mod, "_get_llm", lambda *args, **kwargs: OverEagerLLM())
    monkeypatch.setattr(tools_mod, "fetch_adzuna_jobs", fake_fetch_adzuna)
    monkeypatch.setattr(graph_mod, "fetch_node", wrapped_fetch)

    graph = build_graph()
    result = graph.invoke(
        {"raw_request": "Quantum Cryptography Specialist, Mysore, Karnataka"},
        config={"configurable": {"thread_id": "phase4-niche-1"}},
    )

    assert result["fetch_attempts"] == 2
    assert result["status"] == "completed"
    assert len(result["postings"]) == 6
    assert calls_per_round == [4, 4, 4]
    assert round_snapshots == [
        (0, 30, "Mysore, Karnataka"),
        (1, 60, "Karnataka"),
        (2, 90, "India"),
    ]
    assert any("Broadening search (retry 1/2)" in note for note in result["run_notes"])
    assert any("Broadening search (retry 2/2)" in note for note in result["run_notes"])
    assert any("exhausting 2 broaden-and-refetch retries" in note for note in result["run_notes"])
