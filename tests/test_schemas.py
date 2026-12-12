"""Unit tests for Pydantic v2 schemas and validators in src/scout/schemas.py."""

import pytest
from pydantic import ValidationError

from scout.schemas import (
    ClarifyingDecision,
    HiringOutlook,
    Insight,
    MarketBrief,
    Recommendations,
    RunNotes,
    SearchPlan,
)


def test_clarifying_decision_rejects_more_than_three_questions():
    with pytest.raises(ValidationError, match="At most 3 clarifying questions"):
        ClarifyingDecision(
            is_clear=False,
            questions=["Q1?", "Q2?", "Q3?", "Q4?"],
        )


def test_clarifying_decision_requires_questions_when_unclear():
    with pytest.raises(ValidationError, match="Must provide 1 to 3 questions"):
        ClarifyingDecision(is_clear=False, questions=[])


def test_clarifying_decision_clears_questions_when_clear():
    decision = ClarifyingDecision(
        is_clear=True,
        extracted_role="Data Analyst",
        extracted_location="Bangalore",
        questions=["Unnecessary question?"],
    )
    assert decision.is_clear is True
    assert decision.questions == []


@pytest.mark.parametrize(
    "raw_conf,expected",
    [
        ("High", "High"),
        ("high", "High"),
        (" MEDIUM ", "Medium"),
        ("low", "Low"),
    ],
)
def test_insight_confidence_accepts_and_normalizes_valid_values(raw_conf, expected):
    insight = Insight(
        finding="SQL appears in 80% of postings.",
        confidence=raw_conf,
        supporting_postings=24,
    )
    assert insight.confidence == expected


@pytest.mark.parametrize("bad_conf", ["Very High", "Moderate", "Unknown", "", 123])
def test_insight_confidence_rejects_invalid_values(bad_conf):
    with pytest.raises(ValidationError):
        Insight(
            finding="Some finding",
            confidence=bad_conf,
            supporting_postings=10,
        )


def test_hiring_outlook_enum_enforcement():
    brief = MarketBrief(
        role="Data Analyst",
        location="Bangalore",
        summary="Demand for Data Analysts in Bangalore is steady across 40 active postings. Employers prioritize SQL and Python.",
        insights=[
            Insight(
                finding="SQL is requested in 32 of 40 postings.",
                confidence="High",
                supporting_postings=32,
            )
        ],
        recommendations=Recommendations(
            suggested_job_title="Data Analyst",
            salary_band="INR 800,000 - 1,400,000 / year",
            top_skills_to_lead_with=["SQL", "Python", "Tableau"],
        ),
        hiring_outlook=HiringOutlook.COMPETITIVE,
        outlook_reason="40 active postings compete for experienced SQL and Python talent.",
        run_notes=RunNotes(
            questions_asked=[],
            answers_given=[],
            postings_analysed=40,
            assumptions_made=["Predicted salaries excluded."],
        ),
    )
    assert brief.hiring_outlook == HiringOutlook.COMPETITIVE
    assert brief.hiring_outlook.value == "Competitive"

    with pytest.raises(ValidationError):
        MarketBrief(
            role="Data Analyst",
            location="Bangalore",
            summary="Summary text here.",
            insights=[
                Insight(finding="Valid finding", confidence="Low", supporting_postings=3)
            ],
            recommendations=Recommendations(
                suggested_job_title="Data Analyst",
                salary_band="Not disclosed",
                top_skills_to_lead_with=["SQL"],
            ),
            hiring_outlook="Super Easy",
            outlook_reason="3 postings found.",
            run_notes=RunNotes(postings_analysed=3),
        )


def test_search_plan_country_code_normalization():
    plan = SearchPlan(
        title_variants=["Data Analyst"],
        location="Bangalore",
        country_code="IN",
    )
    assert plan.country_code == "in"
    assert plan.max_days_old == 30
    assert plan.target_count == 50
