"""Offline deterministic robustness harness exercising all 9 edge cases end-to-end."""

import ast
import json
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
import respx
from langgraph.types import Command

import scout.nodes as nodes_mod
import scout.tools as tools_mod
from scout.brief import build_fallback_brief, validate_brief_numbers
from scout.config import settings
from scout.graph import build_graph
from scout.nodes import ClarifiedFields
from scout.schemas import (
    BatchExtraction,
    ClarifyingDecision,
    MarketBrief,
    PostingExtraction,
    SearchPlan,
)


def _make_posting(
    job_id: str,
    title: str = "Data Analyst",
    company: str = "Acme Corp",
    location: str = "Bangalore",
    salary_min: float | None = 800000.0,
    salary_max: float | None = 1200000.0,
    salary_is_predicted: bool = False,
    currency: str = "INR",
    salary_period: str = "year",
    description: str = "SQL, Python, and Power BI required.",
) -> dict[str, Any]:
    return {
        "id": job_id,
        "title": title,
        "company": company,
        "location": location,
        "created": "2026-12-05T10:00:00Z",
        "description": description,
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_is_predicted": salary_is_predicted,
        "currency": currency,
        "salary_period": salary_period,
        "redirect_url": f"https://www.adzuna.in/details/{job_id}",
    }


def _make_raw_adzuna_item(
    job_id: str,
    title: str = "Data Analyst",
    company: str = "Acme Corp",
    location: str = "Bangalore",
    salary_min: float | None = 800000.0,
    salary_max: float | None = 1200000.0,
    salary_is_predicted: str = "0",
) -> dict[str, Any]:
    return {
        "id": job_id,
        "title": title,
        "company": {"display_name": company},
        "location": {"display_name": location},
        "created": "2026-12-05T10:00:00Z",
        "description": "SQL, Python, and Tableau analytics.",
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_is_predicted": salary_is_predicted,
        "redirect_url": f"https://www.adzuna.in/details/{job_id}",
    }


class _FakeToolLLM:
    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return SimpleNamespace(tool_calls=[])


def _default_batch_extract(messages: list[Any]) -> BatchExtraction:
    raw_text = messages[1].content.split(":\n", 1)[1]
    rows = ast.literal_eval(raw_text)
    return BatchExtraction(
        extractions=[
            PostingExtraction(
                posting_id=r["posting_id"],
                canonical_employer=r["company"],
                skills=["SQL", "Python"],
            )
            for r in rows
        ]
    )


def _brief_from_payload(messages: list[Any]) -> MarketBrief:
    raw_json = messages[1].content.split(":\n", 1)[1]
    payload = json.loads(raw_json)
    state_stub = {
        "role": payload["role"],
        "location": payload["location"],
        "currency": payload["target_currency"],
        "clarifying_questions": payload.get("clarifying_questions", []),
        "clarification_answers": payload.get("clarification_answers", []),
    }
    return build_fallback_brief(state_stub, payload["analysis_results"])


def _run_case(
    name: str,
    output_dir: Path,
    raw_request: str,
    clarity_decision: ClarifyingDecision,
    search_plan: SearchPlan,
    fetch_fn=None,
    respx_setup=None,
    clarified_fields: ClarifiedFields | None = None,
    resume_answer: str | None = None,
    fail_brief_once: bool = False,
    currency: str = "INR",
) -> dict[str, Any]:
    out_dir = output_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)
    brief_attempts = {"count": 0}
    send_batches = {"count": 0}

    def fake_structured(schema, messages):
        if schema is ClarifyingDecision:
            return clarity_decision
        if schema is ClarifiedFields:
            assert clarified_fields is not None
            return clarified_fields
        if schema is SearchPlan:
            return search_plan
        if schema is BatchExtraction:
            send_batches["count"] += 1
            return _default_batch_extract(messages)
        if schema is MarketBrief:
            brief_attempts["count"] += 1
            if fail_brief_once and brief_attempts["count"] == 1:
                raise ValueError("Simulated invalid JSON / schema validation error on attempt 1")
            return _brief_from_payload(messages)
        raise AssertionError(f"Unexpected schema: {schema}")

    with ExitStack() as stack:
        stack.enter_context(patch.object(settings, "adzuna_app_id", "test-app-id"))
        stack.enter_context(patch.object(settings, "adzuna_app_key", "test-app-key"))
        stack.enter_context(patch.object(nodes_mod, "_invoke_structured_with_fallback", fake_structured))
        stack.enter_context(patch.object(nodes_mod, "_get_llm", lambda *a, **kw: _FakeToolLLM()))
        stack.enter_context(patch.object(tools_mod.time, "sleep", lambda *_: None))
        if fetch_fn is not None:
            stack.enter_context(patch.object(tools_mod, "fetch_adzuna_jobs", fetch_fn))

        mock_ctx = None
        if respx_setup is not None:
            mock_ctx = stack.enter_context(respx.mock(assert_all_called=True))
            respx_setup(mock_ctx)

        graph = build_graph()
        config = {"configurable": {"thread_id": f"robustness-{name}"}}
        result = graph.invoke(
            {"raw_request": raw_request, "currency": currency, "output_dir": str(out_dir)},
            config=config,
        )
        if resume_answer is not None:
            snapshot = graph.get_state(config)
            assert snapshot.next == ("ask_user",), f"{name}: expected pause at ask_user, got {snapshot.next}"
            result = graph.invoke(Command(resume=resume_answer), config=config)

    json_path = out_dir / "brief.json"
    md_path = out_dir / "brief.md"
    assert json_path.exists(), f"{name}: missing brief.json"
    assert md_path.exists(), f"{name}: missing brief.md"

    brief_data = json.loads(json_path.read_text(encoding="utf-8"))
    brief_model = MarketBrief.model_validate(brief_data)
    md_text = md_path.read_text(encoding="utf-8")
    ok_numbers, ungrounded = validate_brief_numbers(md_text, result["analysis_results"])
    assert ok_numbers, f"{name}: ungrounded numbers {ungrounded}"

    return {
        "case": name,
        "status": result["status"],
        "fetch_attempts": result.get("fetch_attempts", 0),
        "send_batches": send_batches["count"],
        "brief_attempts": brief_attempts["count"],
        "brief": brief_model,
        "markdown": md_text,
        "state": result,
        "json_path": str(json_path),
        "md_path": str(md_path),
    }


def run_all_cases(output_root: Path | None = None) -> list[dict[str, Any]]:
    """Execute all 9 required robustness edge cases and return structured summaries."""
    root = output_root or Path("samples/robustness")
    results: list[dict[str, Any]] = []

    # 1. 0_postings
    r1 = _run_case(
        name="0_postings",
        output_dir=root,
        raw_request="Quantum Cryptography Specialist, Mysore",
        clarity_decision=ClarifyingDecision(
            is_clear=True,
            extracted_role="Quantum Cryptography Specialist",
            extracted_location="Mysore",
            extracted_currency="INR",
        ),
        search_plan=SearchPlan(
            title_variants=["Quantum Cryptography Specialist"],
            location="Mysore",
            country_code="in",
            max_days_old=30,
            target_count=50,
        ),
        fetch_fn=lambda **kw: {"ok": True, "postings": [], "total_available": 0, "error": None},
    )
    assert r1["fetch_attempts"] == 2
    assert r1["brief"].run_notes.postings_analysed == 0
    assert r1["brief"].insights[0].confidence == "Low"
    results.append(
        {
            **r1,
            "result_label": "PASS (0 postings, 2 retries)",
            "summary_line": f"{r1['brief'].hiring_outlook.value}; Low confidence; 0 postings after 2 retries",
        }
    )

    # 2. 3_postings
    counter_3 = {"n": 0}

    def fetch_3(**kw):
        counter_3["n"] += 1
        i = counter_3["n"]
        return {
            "ok": True,
            "postings": [_make_posting(f"p3-{i}", title=f"Rust Embedded Architect {i}", company=f"Lab {i}")],
            "total_available": 1,
            "error": None,
        }

    r2 = _run_case(
        name="3_postings",
        output_dir=root,
        raw_request="Rust Embedded Architect, Pune",
        clarity_decision=ClarifyingDecision(
            is_clear=True,
            extracted_role="Rust Embedded Architect",
            extracted_location="Pune",
            extracted_currency="INR",
        ),
        search_plan=SearchPlan(
            title_variants=["Rust Embedded Architect"],
            location="Pune",
            country_code="in",
            max_days_old=30,
            target_count=50,
        ),
        fetch_fn=fetch_3,
    )
    assert r2["fetch_attempts"] == 2
    assert r2["brief"].run_notes.postings_analysed == 3
    assert r2["brief"].insights[0].confidence == "Low"
    assert any("exhausting 2 broaden-and-refetch retries" in n for n in r2["state"]["run_notes"])
    results.append(
        {
            **r2,
            "result_label": "PASS (3 postings, 2 retries)",
            "summary_line": f"{r2['brief'].hiring_outlook.value}; Low confidence; 3 postings (shortfall logged)",
        }
    )

    # 3. 250_postings
    postings_250 = [
        _make_posting(f"p250-{i}", title="Backend Engineer", company=f"Employer {i}", location="Bangalore")
        for i in range(250)
    ]
    r3 = _run_case(
        name="250_postings",
        output_dir=root,
        raw_request="Backend Engineer, Bangalore",
        clarity_decision=ClarifyingDecision(
            is_clear=True,
            extracted_role="Backend Engineer",
            extracted_location="Bangalore",
            extracted_currency="INR",
        ),
        search_plan=SearchPlan(
            title_variants=["Backend Engineer"],
            location="Bangalore",
            country_code="in",
            max_days_old=30,
            target_count=250,
        ),
        fetch_fn=lambda **kw: {"ok": True, "postings": postings_250, "total_available": 250, "error": None},
    )
    assert r3["send_batches"] == 5
    assert r3["brief"].run_notes.postings_analysed == 250
    assert r3["brief"].insights[0].confidence == "High"
    results.append(
        {
            **r3,
            "result_label": "PASS (5 Send batches of 50)",
            "summary_line": f"{r3['brief'].hiring_outlook.value}; High confidence; 250 postings analysed",
        }
    )

    # 4. no_salary_at_all
    postings_no_sal = [
        _make_posting(
            f"pns-{i}",
            title="Product Analyst",
            company=f"Firm {i}",
            location="Mumbai",
            salary_min=None if i % 2 == 0 else 900000.0,
            salary_max=None if i % 2 == 0 else 1100000.0,
            salary_is_predicted=(i % 2 == 1),
            salary_period="unknown" if i % 2 == 0 else "year",
        )
        for i in range(15)
    ]
    r4 = _run_case(
        name="no_salary_at_all",
        output_dir=root,
        raw_request="Product Analyst, Mumbai",
        clarity_decision=ClarifyingDecision(
            is_clear=True,
            extracted_role="Product Analyst",
            extracted_location="Mumbai",
            extracted_currency="INR",
        ),
        search_plan=SearchPlan(
            title_variants=["Product Analyst"],
            location="Mumbai",
            country_code="in",
            max_days_old=30,
            target_count=15,
        ),
        fetch_fn=lambda **kw: {"ok": True, "postings": postings_no_sal, "total_available": 15, "error": None},
    )
    assert r4["state"]["analysis_results"]["compensation"]["disclosure_rate_pct"] == 0.0
    assert "Not disclosed" in r4["brief"].recommendations.salary_band
    assert any("salary_is_predicted=True" in a for a in r4["brief"].run_notes.assumptions_made)
    results.append(
        {
            **r4,
            "result_label": "PASS (0.0% disclosed)",
            "summary_line": f"{r4['brief'].hiring_outlook.value}; Medium confidence; Salary band: Not disclosed",
        }
    )

    # 5. mixed_hourly_and_annual
    postings_mixed = [
        _make_posting(
            f"pmh-{i}",
            title="Data Engineer",
            company=f"Tech {i}",
            location="Austin, Texas",
            salary_min=40.0 if i < 6 else 95000.0,
            salary_max=50.0 if i < 6 else 115000.0,
            salary_is_predicted=False,
            currency="USD",
            salary_period="hour" if i < 6 else "year",
        )
        for i in range(12)
    ]
    r5 = _run_case(
        name="mixed_hourly_and_annual",
        output_dir=root,
        raw_request="Data Engineer, Austin, Texas",
        clarity_decision=ClarifyingDecision(
            is_clear=True,
            extracted_role="Data Engineer",
            extracted_location="Austin, Texas",
            extracted_currency="INR",
        ),
        search_plan=SearchPlan(
            title_variants=["Data Engineer"],
            location="Austin, Texas",
            country_code="us",
            max_days_old=30,
            target_count=12,
        ),
        fetch_fn=lambda **kw: {"ok": True, "postings": postings_mixed, "total_available": 12, "error": None},
        currency="INR",
    )
    comp5 = r5["state"]["analysis_results"]["compensation"]
    assert comp5["currency"] == "INR" and comp5["period"] == "year"
    assert any("2,000 hours/year" in a for a in r5["brief"].run_notes.assumptions_made)
    assert any("USD->INR=84.0" in a for a in r5["brief"].run_notes.assumptions_made)
    results.append(
        {
            **r5,
            "result_label": "PASS (hourly*2000 + FX->INR)",
            "summary_line": f"{r5['brief'].hiring_outlook.value}; Medium confidence; Median {comp5['currency']} {int(comp5['median_annual']):,}/yr",
        }
    )

    # 6. adzuna_429_then_succeeds
    payload_429 = {
        "count": 12,
        "results": [
            _make_raw_adzuna_item(f"p429-{i}", title="Data Analyst", company=f"Org {i}")
            for i in range(12)
        ],
    }

    def setup_429(mock: respx.MockRouter) -> None:
        mock.get("https://api.adzuna.com/v1/api/jobs/in/search/1").mock(
            side_effect=[
                httpx.Response(429, text="Rate limited"),
                httpx.Response(429, text="Rate limited"),
                httpx.Response(200, json=payload_429),
            ]
        )

    r6 = _run_case(
        name="adzuna_429_then_succeeds",
        output_dir=root,
        raw_request="Data Analyst, Bangalore",
        clarity_decision=ClarifyingDecision(
            is_clear=True,
            extracted_role="Data Analyst",
            extracted_location="Bangalore",
            extracted_currency="INR",
        ),
        search_plan=SearchPlan(
            title_variants=["Data Analyst"],
            location="Bangalore",
            country_code="in",
            max_days_old=30,
            target_count=10,
        ),
        respx_setup=setup_429,
    )
    assert r6["brief"].run_notes.postings_analysed == 12
    assert r6["brief"].insights[0].confidence == "Medium"
    results.append(
        {
            **r6,
            "result_label": "PASS (429x2 -> 200)",
            "summary_line": f"{r6['brief'].hiring_outlook.value}; Medium confidence; 12 postings recovered",
        }
    )

    # 7. adzuna_timeout
    def setup_timeout(mock: respx.MockRouter) -> None:
        mock.get("https://api.adzuna.com/v1/api/jobs/in/search/1").mock(
            side_effect=httpx.ReadTimeout("Simulated socket timeout")
        )

    r7 = _run_case(
        name="adzuna_timeout",
        output_dir=root,
        raw_request="MLOps Engineer, Hyderabad",
        clarity_decision=ClarifyingDecision(
            is_clear=True,
            extracted_role="MLOps Engineer",
            extracted_location="Hyderabad",
            extracted_currency="INR",
        ),
        search_plan=SearchPlan(
            title_variants=["MLOps Engineer"],
            location="Hyderabad",
            country_code="in",
            max_days_old=30,
            target_count=10,
        ),
        respx_setup=setup_timeout,
    )
    assert r7["brief"].run_notes.postings_analysed == 0
    assert any("timed out" in n.lower() for n in r7["state"]["run_notes"])
    results.append(
        {
            **r7,
            "result_label": "PASS (timeout caught safely)",
            "summary_line": f"{r7['brief'].hiring_outlook.value}; Low confidence; Timeout logged (0 postings)",
        }
    )

    # 8. vague_answer_anywhere
    postings_vague = [
        _make_posting(
            f"pv-{i}",
            title="Software Engineer",
            company=f"Texas Co {i}",
            location="Texas",
            currency="USD",
        )
        for i in range(10)
    ]
    r8 = _run_case(
        name="vague_answer_anywhere",
        output_dir=root,
        raw_request="Engineer, Texas",
        clarity_decision=ClarifyingDecision(
            is_clear=False,
            extracted_role="Engineer",
            extracted_location="Texas",
            questions=["Which engineering discipline and city in Texas?"],
        ),
        clarified_fields=ClarifiedFields(
            role="Software Engineer",
            location="Texas",
            currency="USD",
            is_vague_answer=True,
            vagueness_note="User replied 'anywhere' without specifying a city.",
        ),
        resume_answer="anywhere",
        search_plan=SearchPlan(
            title_variants=["Software Engineer"],
            location="Texas",
            country_code="us",
            max_days_old=30,
            target_count=10,
        ),
        fetch_fn=lambda **kw: {"ok": True, "postings": postings_vague, "total_available": 10, "error": None},
        currency="USD",
    )
    assert r8["state"]["clarification_done"] is True
    assert any("Vague clarification answer recorded" in n for n in r8["state"]["run_notes"])
    assert r8["brief"].run_notes.postings_analysed == 10
    results.append(
        {
            **r8,
            "result_label": "PASS (paused, resumed once)",
            "summary_line": f"{r8['brief'].hiring_outlook.value}; Medium confidence; Vague answer logged",
        }
    )

    # 9. llm_invalid_json_once
    postings_retry = [
        _make_posting(f"pr-{i}", title="Data Scientist", company=f"DS Lab {i}", location="Bangalore")
        for i in range(10)
    ]
    r9 = _run_case(
        name="llm_invalid_json_once",
        output_dir=root,
        raw_request="Data Scientist, Bangalore",
        clarity_decision=ClarifyingDecision(
            is_clear=True,
            extracted_role="Data Scientist",
            extracted_location="Bangalore",
            extracted_currency="INR",
        ),
        search_plan=SearchPlan(
            title_variants=["Data Scientist"],
            location="Bangalore",
            country_code="in",
            max_days_old=30,
            target_count=10,
        ),
        fetch_fn=lambda **kw: {"ok": True, "postings": postings_retry, "total_available": 10, "error": None},
        fail_brief_once=True,
    )
    assert r9["brief_attempts"] == 2
    assert any("primary-model retry" in n for n in r9["state"]["run_notes"])
    results.append(
        {
            **r9,
            "result_label": "PASS (retried invalid JSON)",
            "summary_line": f"{r9['brief'].hiring_outlook.value}; Medium confidence; Succeeded on attempt 2",
        }
    )

    return results


def main() -> None:
    results = run_all_cases()
    print("| Case | Result | What the Brief Says |")
    print("| --- | --- | --- |")
    for row in results:
        print(f"| `{row['case']}` | {row['result_label']} | {row['summary_line']} |")


if __name__ == "__main__":
    main()
