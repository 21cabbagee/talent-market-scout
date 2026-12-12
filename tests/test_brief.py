"""Tests for Phase 6 MarketBrief generation, numeric grounding, fallback, and file export."""

import json
from pathlib import Path

import scout.nodes as nodes_mod
from scout.brief import (
    CONFIDENCE_JUSTIFICATION,
    DEMAND_ONLY_CAVEAT,
    assign_confidence,
    generate_market_brief,
    render_brief_markdown,
    validate_brief_numbers,
)
from scout.config import settings
from scout.schemas import (
    HiringOutlook,
    Insight,
    MarketBrief,
    Recommendations,
    RunNotes,
)


def _sample_stats() -> dict:
    return {
        "total_postings": 35,
        "median_age_days": 8.5,
        "top_employers": [
            {"employer": "Acme Corp", "count": 6},
            {"employer": "Beta Labs", "count": 4},
        ],
        "compensation": {
            "disclosed_count": 12,
            "disclosure_rate_pct": 34.3,
            "median_annual": 1200000.0,
            "p25_annual": 900000.0,
            "p75_annual": 1500000.0,
            "currency": "INR",
            "period": "year",
        },
        "top_skills": [
            {"skill": "SQL", "count": 28, "share_pct": 80.0},
            {"skill": "Python", "count": 21, "share_pct": 60.0},
        ],
        "assumptions": [
            "Adzuna predicted salaries (salary_is_predicted=True) were treated as not disclosed and excluded from compensation statistics."
        ],
    }


def _sample_state(stats: dict, output_dir: Path | None = None) -> dict:
    return {
        "raw_request": "Data Analyst, Bangalore",
        "role": "Data Analyst",
        "location": "Bangalore",
        "currency": "INR",
        "clarifying_questions": [],
        "clarification_answers": None,
        "analysis_results": stats,
        "output_dir": str(output_dir) if output_dir else None,
    }


def test_confidence_threshold_boundaries() -> None:
    assert assign_confidence(30) == "High"
    assert assign_confidence(45) == "High"
    assert assign_confidence(29) == "Medium"
    assert assign_confidence(10) == "Medium"
    assert assign_confidence(9) == "Low"
    assert assign_confidence(0) == "Low"


def test_validate_brief_numbers_catches_fabricated_numbers() -> None:
    stats = _sample_stats()
    grounded_md = (
        "Observed 35 postings with median age 8.5 days. SQL appears in 28 postings (80.0%). "
        "Median pay is INR 1,200,000 (P25 INR 900,000, P75 INR 1,500,000 across 12 postings, 34.3%)."
    )
    ok, bad = validate_brief_numbers(grounded_md, stats)
    assert ok is True
    assert bad == []

    hallucinated_md = (
        "Observed 35 postings. Median pay is INR 999,999 and 87% of employers require Rust."
    )
    ok_bad, ungrounded = validate_brief_numbers(hallucinated_md, stats)
    assert ok_bad is False
    assert 999999.0 in ungrounded
    assert 87.0 in ungrounded


def test_grounding_failure_triggers_retry_fallback_model_and_template_fallback() -> None:
    stats = _sample_stats()
    state = _sample_state(stats)
    calls: list[tuple[str, int]] = []

    def always_hallucinating_invoke(model_name, schema, messages):
        calls.append((model_name, len(messages)))
        return MarketBrief(
            role="Data Analyst",
            location="Bangalore",
            summary="Fabricated summary quoting INR 999,999 and 87% demand.",
            insights=[
                Insight(
                    finding="87% of postings offer INR 999,999.",
                    confidence="High",
                    supporting_postings=35,
                )
            ],
            recommendations=Recommendations(
                suggested_job_title="Data Analyst",
                salary_band="INR 999,999 / year",
                top_skills_to_lead_with=["SQL", "Python"],
            ),
            hiring_outlook=HiringOutlook.COMPETITIVE,
            outlook_reason="87% demand rate across 35 postings.",
            run_notes=RunNotes(postings_analysed=35, assumptions_made=[]),
        )

    brief, md, extra_notes = generate_market_brief(state, invoke_fn=always_hallucinating_invoke)

    assert calls == [
        (settings.gemini_model, 2),
        (settings.gemini_model, 3),
        (settings.gemini_fallback_model, 3),
    ]
    assert any("deterministic Python fallback brief" in note for note in extra_notes)
    ok, ungrounded = validate_brief_numbers(md, stats)
    assert ok is True
    assert ungrounded == []
    assert "999,999" not in md
    assert "1,200,000" in md
    assert CONFIDENCE_JUSTIFICATION in brief.run_notes.assumptions_made


def test_grounding_recovers_on_fallback_model() -> None:
    stats = _sample_stats()
    state = _sample_state(stats)
    calls: list[str] = []

    def recover_on_fallback(model_name, schema, messages):
        calls.append(model_name)
        if model_name == settings.gemini_model:
            return MarketBrief(
                role="Data Analyst",
                location="Bangalore",
                summary="Hallucinated 87% growth across 35 postings.",
                insights=[
                    Insight(
                        finding="87% growth observed.",
                        confidence="High",
                        supporting_postings=35,
                    )
                ],
                recommendations=Recommendations(
                    suggested_job_title="Data Analyst",
                    salary_band="INR 900,000 - 1,500,000 / year",
                    top_skills_to_lead_with=["SQL"],
                ),
                hiring_outlook=HiringOutlook.COMPETITIVE,
                outlook_reason="35 active postings.",
                run_notes=RunNotes(postings_analysed=35),
            )
        return MarketBrief(
            role="Data Analyst",
            location="Bangalore",
            summary="Observed 35 active Data Analyst postings in Bangalore with 8.5 days median age.",
            insights=[
                Insight(
                    finding="SQL appears in 28 postings (80.0%).",
                    confidence="Medium",
                    supporting_postings=28,
                )
            ],
            recommendations=Recommendations(
                suggested_job_title="Data Analyst",
                salary_band="INR 900,000 - 1,500,000 / year (median INR 1,200,000)",
                top_skills_to_lead_with=["SQL", "Python"],
            ),
            hiring_outlook=HiringOutlook.COMPETITIVE,
            outlook_reason="35 active postings observed with 34.3% salary disclosure.",
            run_notes=RunNotes(postings_analysed=35),
        )

    brief, md, extra_notes = generate_market_brief(state, invoke_fn=recover_on_fallback)
    assert calls == [settings.gemini_model, settings.gemini_model, settings.gemini_fallback_model]
    assert any(settings.gemini_fallback_model in note for note in extra_notes)
    assert brief.hiring_outlook == HiringOutlook.COMPETITIVE
    assert DEMAND_ONLY_CAVEAT in md


def test_write_brief_node_writes_json_and_md_to_output_dir(tmp_path: Path, monkeypatch) -> None:
    stats = _sample_stats()
    state = _sample_state(stats, output_dir=tmp_path)

    def fake_structured(schema, messages):
        assert schema is MarketBrief
        return MarketBrief(
            role="Data Analyst",
            location="Bangalore",
            summary="35 active Data Analyst postings in Bangalore with median pay INR 1,200,000.",
            insights=[
                Insight(
                    finding="SQL is requested in 28 postings (80.0%).",
                    confidence="Medium",
                    supporting_postings=28,
                )
            ],
            recommendations=Recommendations(
                suggested_job_title="Data Analyst",
                salary_band="INR 900,000 - 1,500,000 / year",
                top_skills_to_lead_with=["SQL", "Python"],
            ),
            hiring_outlook=HiringOutlook.COMPETITIVE,
            outlook_reason="35 active postings in Bangalore with 8.5 days median age.",
            run_notes=RunNotes(postings_analysed=35),
        )

    monkeypatch.setattr(nodes_mod, "_invoke_structured_with_fallback", fake_structured)
    out = nodes_mod.write_brief_node(state)

    assert out["status"] == "completed"
    json_path = tmp_path / "brief.json"
    md_path = tmp_path / "brief.md"
    assert json_path.exists()
    assert md_path.exists()

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["hiring_outlook"] == HiringOutlook.COMPETITIVE.value
    assert CONFIDENCE_JUSTIFICATION in loaded["run_notes"]["assumptions_made"]

    md_text = md_path.read_text(encoding="utf-8")
    assert DEMAND_ONLY_CAVEAT in md_text
    assert "## Hiring Outlook" in md_text
    assert "Competitive" in md_text
