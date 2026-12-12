"""Tests for Phase 5 parallel Send batch extraction and deterministic market analysis."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from langgraph.types import Send

import scout.nodes as nodes_mod
import scout.tools as tools_mod
from scout.analysis import (
    BATCH_SIZE,
    chunk_postings,
    compute_market_stats,
    extract_batch_entities,
    normalize_skill,
)
from scout.graph import build_graph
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


def _twelve_posting_fixture(ref_time: datetime) -> tuple[list[dict], list[dict]]:
    ages = [1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 20, 30]
    companies = [
        ("Alpha Corp Pvt Ltd", "Alpha Corp"),
        ("Alpha Corp India", "Alpha Corp"),
        ("Alpha Corp", "Alpha Corp"),
        ("Beta Labs Inc", "Beta Labs"),
        ("Beta Labs", "Beta Labs"),
        ("Beta Labs Pvt Ltd", "Beta Labs"),
        ("Gamma Systems", "Gamma Systems"),
        ("Gamma Systems", "Unknown"),
        ("Delta Data", "Delta Data"),
        ("Delta Data", "Delta Data"),
        ("Epsilon AI", "Epsilon AI"),
        ("Zeta Cloud", "Zeta Cloud"),
    ]
    salaries = [
        (900000.0, 1100000.0, True, "INR", "year"),   # p1: predicted -> excluded
        (800000.0, None, False, "INR", "year"),        # p2: missing max -> excluded
        (None, 1200000.0, False, "INR", "year"),       # p3: missing min -> excluded
        (None, None, False, "INR", "unknown"),         # p4: undisclosed
        (None, None, False, "INR", "unknown"),         # p5: undisclosed
        (None, None, False, "INR", "unknown"),         # p6: undisclosed
        (None, None, False, "INR", "unknown"),         # p7: undisclosed
        (None, None, False, "INR", "unknown"),         # p8: undisclosed
        (600000.0, 1000000.0, False, "INR", "year"),   # p9: 800,000 INR
        (1000000.0, 1400000.0, False, "INR", "year"),  # p10: 1,200,000 INR
        (300.0, 400.0, False, "INR", "hour"),          # p11: 350 * 2000 = 700,000 INR
        (15000.0, 25000.0, False, "USD", "year"),      # p12: 20,000 * 84 = 1,680,000 INR
    ]
    skill_lists = [
        ["Postgres", "PostgreSQL", "postgres", "JS"],
        ["postgresql", "JavaScript", "Node"],
        ["PostgreSQL", "nodejs", "node.js", "k8s"],
        ["Kubernetes", "k8s", "js"],
        ["Postgres", "Python", "py"],
        ["PostgreSQL", "Python3"],
        ["Node.js", "JavaScript"],
        ["Kubernetes", "TypeScript", "ts"],
        ["SQL"],
        ["SQL", "PowerBI", "power bi"],
        ["AWS", "amazon web services"],
        ["React", "reactjs"],
    ]

    postings: list[dict] = []
    extractions: list[dict] = []
    for i in range(12):
        pid = f"p{i + 1}"
        created = (ref_time - timedelta(days=ages[i])).isoformat().replace("+00:00", "Z")
        raw_comp, canon_comp = companies[i]
        smin, smax, pred, curr, period = salaries[i]
        postings.append(
            {
                "id": pid,
                "title": "Software Engineer",
                "company": raw_comp,
                "location": "Bangalore",
                "created": created,
                "description": "Engineering role",
                "salary_min": smin,
                "salary_max": smax,
                "salary_is_predicted": pred,
                "currency": curr,
                "salary_period": period,
                "redirect_url": f"https://www.adzuna.in/details/{pid}",
            }
        )
        extractions.append(
            {
                "posting_id": pid,
                "canonical_employer": canon_comp,
                "skills": skill_lists[i],
            }
        )
    return postings, extractions


def test_normalize_skill_aliases() -> None:
    assert normalize_skill("postgres") == "PostgreSQL"
    assert normalize_skill("PostgreSQL") == "PostgreSQL"
    assert normalize_skill("js") == "JavaScript"
    assert normalize_skill("nodejs") == "Node.js"
    assert normalize_skill("k8s") == "Kubernetes"
    assert normalize_skill("powerbi") == "Power BI"


def test_compute_market_stats_exact_ground_truth_twelve_postings() -> None:
    ref_time = datetime(2026, 12, 12, 0, 0, 0, tzinfo=timezone.utc)
    postings, extractions = _twelve_posting_fixture(ref_time)

    stats = compute_market_stats(
        postings=postings,
        extractions=extractions,
        target_currency="INR",
        reference_time=ref_time,
    )

    assert stats["total_postings"] == 12
    assert stats["median_age_days"] == 7.0

    assert stats["top_employers"] == [
        {"employer": "Alpha Corp", "count": 3},
        {"employer": "Beta Labs", "count": 3},
        {"employer": "Delta Data", "count": 2},
        {"employer": "Gamma Systems", "count": 2},
        {"employer": "Epsilon AI", "count": 1},
    ]

    comp = stats["compensation"]
    assert comp["disclosed_count"] == 4
    assert comp["disclosure_rate_pct"] == 33.3
    assert comp["p25_annual"] == 775000.0
    assert comp["median_annual"] == 1000000.0
    assert comp["p75_annual"] == 1320000.0
    assert comp["currency"] == "INR"
    assert comp["period"] == "year"

    skills = {item["skill"]: item for item in stats["top_skills"]}
    assert skills["PostgreSQL"] == {"skill": "PostgreSQL", "count": 5, "share_pct": 41.7}
    assert skills["JavaScript"] == {"skill": "JavaScript", "count": 4, "share_pct": 33.3}
    assert skills["Kubernetes"] == {"skill": "Kubernetes", "count": 3, "share_pct": 25.0}
    assert skills["Node.js"] == {"skill": "Node.js", "count": 3, "share_pct": 25.0}
    assert skills["Python"] == {"skill": "Python", "count": 2, "share_pct": 16.7}
    assert skills["SQL"] == {"skill": "SQL", "count": 2, "share_pct": 16.7}

    assumptions_text = " ".join(stats["assumptions"])
    assert "salary_is_predicted=True" in assumptions_text
    assert "2,000 hours/year" in assumptions_text
    assert "USD->INR=84.0" in assumptions_text


def test_extract_batch_entities_fallback_on_llm_error() -> None:
    postings = [
        {
            "id": "x1",
            "title": "Backend Engineer",
            "company": "Acme Tech",
            "description": "Need Python3, PostgreSQL, k8s, and Node.js experience.",
        }
    ]

    def failing_invoke(schema, messages):
        raise RuntimeError("Simulated Gemini outage")

    extracted = extract_batch_entities(postings, invoke_fn=failing_invoke)
    assert len(extracted) == 1
    assert extracted[0]["posting_id"] == "x1"
    assert extracted[0]["canonical_employer"] == "Acme Tech"
    assert {"Python", "PostgreSQL", "Kubernetes", "Node.js"}.issubset(
        set(extracted[0]["skills"])
    )


def test_250_postings_splits_into_5_batches_and_dispatches_send_api(monkeypatch) -> None:
    postings_250 = [
        {
            "id": f"job-{i}",
            "title": "Backend Engineer",
            "company": f"Employer {i}",
            "location": "Bangalore",
            "created": "2026-12-10T00:00:00Z",
            "description": "Python and PostgreSQL",
            "salary_min": 1000000.0,
            "salary_max": 1400000.0,
            "salary_is_predicted": False,
            "currency": "INR",
            "salary_period": "year",
            "redirect_url": f"https://www.adzuna.in/details/{i}",
        }
        for i in range(250)
    ]

    chunks = chunk_postings(postings_250)
    assert len(chunks) == 5
    assert all(len(c) == BATCH_SIZE for c in chunks)

    dispatched = nodes_mod.route_to_batches({"postings": postings_250})
    assert isinstance(dispatched, list)
    assert len(dispatched) == 5
    assert all(isinstance(item, Send) for item in dispatched)
    assert [item.node for item in dispatched] == ["extract_batch"] * 5
    assert [item.arg["batch_index"] for item in dispatched] == [0, 1, 2, 3, 4]

    batch_call_sizes: list[int] = []

    def fake_structured(schema, messages):
        if schema is ClarifyingDecision:
            return ClarifyingDecision(
                is_clear=True,
                extracted_role="Backend Engineer",
                extracted_location="Bangalore",
                extracted_currency="INR",
            )
        if schema is SearchPlan:
            return SearchPlan(
                title_variants=["Backend Engineer"],
                location="Bangalore",
                country_code="in",
                max_days_old=30,
                target_count=250,
            )
        if schema is BatchExtraction:
            import ast

            raw_text = messages[1].content.split(":\n", 1)[1]
            rows = ast.literal_eval(raw_text)
            batch_call_sizes.append(len(rows))
            return BatchExtraction(
                extractions=[
                    PostingExtraction(
                        posting_id=r["posting_id"],
                        canonical_employer=r["company"],
                        skills=["Python", "postgres"],
                    )
                    for r in rows
                ]
            )
        if schema is MarketBrief:
            return MarketBrief(
                role="Backend Engineer",
                location="Bangalore",
                summary="Observed 250 active Backend Engineer postings in Bangalore.",
                insights=[
                    Insight(
                        finding="PostgreSQL appears in 250 of 250 postings (100.0%).",
                        confidence="High",
                        supporting_postings=250,
                    )
                ],
                recommendations=Recommendations(
                    suggested_job_title="Backend Engineer",
                    salary_band="INR 1,000,000 - 1,400,000 / year",
                    top_skills_to_lead_with=["PostgreSQL", "Python"],
                ),
                hiring_outlook=HiringOutlook.COMPETITIVE,
                outlook_reason="250 active postings observed in Bangalore.",
                run_notes=RunNotes(postings_analysed=250, assumptions_made=[]),
            )
        raise AssertionError(f"Unexpected schema {schema}")

    class FakeLLM:
        def bind_tools(self, tools):
            return self

        def invoke(self, messages):
            return SimpleNamespace(tool_calls=[])

    monkeypatch.setattr(nodes_mod, "_invoke_structured_with_fallback", fake_structured)
    monkeypatch.setattr(nodes_mod, "_get_llm", lambda *args, **kwargs: FakeLLM())
    monkeypatch.setattr(
        tools_mod,
        "fetch_adzuna_jobs",
        lambda **kwargs: {
            "ok": True,
            "postings": postings_250,
            "total_available": 250,
            "error": None,
        },
    )

    graph = build_graph()
    result = graph.invoke(
        {"raw_request": "Backend Engineer, Bangalore"},
        config={"configurable": {"thread_id": "phase5-250-send"}},
    )

    assert sorted(batch_call_sizes) == [50, 50, 50, 50, 50]
    assert result["status"] == "completed"
    assert len(result["batch_extractions"]) == 250
    assert result["analysis_results"]["total_postings"] == 250
    assert result["analysis_results"]["top_skills"][0] == {
        "skill": "PostgreSQL",
        "count": 250,
        "share_pct": 100.0,
    }
