"""Unit tests for Adzuna API client, normalization, deduplication, and retries."""

import json
from pathlib import Path

import httpx
import pytest
import respx

from scout.config import settings
from scout.tools import (
    dedupe_postings,
    fetch_adzuna_jobs,
    normalize_adzuna_job,
    search_jobs,
)


@pytest.fixture(autouse=True)
def _mock_adzuna_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "adzuna_app_id", "test_app_id")
    monkeypatch.setattr(settings, "adzuna_app_key", "test_app_key")


def _sample_raw_job(
    job_id: str = "1001",
    title: str = "Data Analyst",
    company: str = "Acme Analytics",
    location: str = "Bangalore, Karnataka",
    salary_min: float | None = 800000.0,
    salary_max: float | None = 1200000.0,
    salary_is_predicted: str = "0",
) -> dict:
    return {
        "id": job_id,
        "title": title,
        "company": {"display_name": company},
        "location": {"display_name": location},
        "created": "2026-12-01T10:00:00Z",
        "description": "SQL, Python, and BI dashboards.",
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_is_predicted": salary_is_predicted,
        "redirect_url": f"https://www.adzuna.in/details/{job_id}",
    }


def test_normalize_adzuna_job_fields_and_salary_period() -> None:
    annual = normalize_adzuna_job(
        _sample_raw_job(salary_min=600000, salary_max=1000000, salary_is_predicted="1"),
        country_code="in",
    )
    assert annual["salary_is_predicted"] is True
    assert annual["salary_period"] == "year"
    assert annual["currency"] == "INR"

    hourly = normalize_adzuna_job(
        _sample_raw_job(salary_min=25, salary_max=45, salary_is_predicted="0"),
        country_code="us",
    )
    assert hourly["salary_is_predicted"] is False
    assert hourly["salary_period"] == "hour"
    assert hourly["currency"] == "USD"

    unknown = normalize_adzuna_job(
        _sample_raw_job(salary_min=None, salary_max=None),
        country_code="in",
    )
    assert unknown["salary_period"] == "unknown"


def test_fetch_adzuna_jobs_success_and_saves_raw_json(tmp_path: Path) -> None:
    payload = {
        "count": 42,
        "results": [
            _sample_raw_job(job_id="1001", title="Data Analyst"),
            _sample_raw_job(job_id="1002", title="Senior Data Analyst", salary_is_predicted="1"),
        ],
    }

    with respx.mock(assert_all_called=True) as mock:
        route = mock.get("https://api.adzuna.com/v1/api/jobs/in/search/1").mock(
            return_value=httpx.Response(200, json=payload)
        )
        result = fetch_adzuna_jobs(
            query="Data Analyst",
            location="Bangalore",
            max_days_old=30,
            page=1,
            country_code="in",
            save_raw=True,
            raw_save_dir=tmp_path,
            backoff_base=0.0,
        )

    assert route.call_count == 1
    assert result["ok"] is True
    assert result["error"] is None
    assert result["total_available"] == 42
    assert len(result["postings"]) == 2
    assert result["postings"][0]["id"] == "1001"
    assert result["postings"][1]["salary_is_predicted"] is True

    saved_files = list(tmp_path.glob("adzuna_*.json"))
    assert len(saved_files) == 1
    assert json.loads(saved_files[0].read_text(encoding="utf-8")) == payload


def test_fetch_adzuna_jobs_retries_429_and_503_before_succeeding() -> None:
    payload = {"count": 1, "results": [_sample_raw_job(job_id="2001")]}

    with respx.mock(assert_all_called=True) as mock:
        route = mock.get("https://api.adzuna.com/v1/api/jobs/in/search/1").mock(
            side_effect=[
                httpx.Response(429, text="Rate limit exceeded"),
                httpx.Response(503, text="Service unavailable"),
                httpx.Response(200, json=payload),
            ]
        )
        result = fetch_adzuna_jobs(
            query="Data Analyst",
            location="Bangalore",
            backoff_base=0.0,
        )

    assert route.call_count == 3
    assert result["ok"] is True
    assert result["error"] is None
    assert len(result["postings"]) == 1
    assert result["postings"][0]["id"] == "2001"


def test_fetch_adzuna_jobs_timeout_returns_error_without_raising() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.get("https://api.adzuna.com/v1/api/jobs/in/search/1").mock(
            side_effect=httpx.ReadTimeout("Timed out")
        )
        result = fetch_adzuna_jobs(
            query="Data Analyst",
            location="Bangalore",
            backoff_base=0.0,
        )

    assert route.call_count == 3
    assert result["ok"] is False
    assert result["postings"] == []
    assert result["total_available"] == 0
    assert result["error"] is not None
    assert "timed out" in result["error"].lower()


def test_dedupe_postings_two_stage() -> None:
    postings = [
        {
            "id": "101",
            "title": "Data Analyst",
            "company": "Acme Corp",
            "location": "Bangalore",
        },
        {
            "id": "101",
            "title": "Different Title Same ID",
            "company": "Other Corp",
            "location": "Mumbai",
        },
        {
            "id": "102",
            "title": "  data analyst! ",
            "company": "Acme, Corp.",
            "location": "bangalore",
        },
        {
            "id": "103",
            "title": "Senior Data Analyst",
            "company": "Acme Corp",
            "location": "Bangalore",
        },
    ]

    deduped = dedupe_postings(postings)
    assert [item["id"] for item in deduped] == ["101", "103"]


def test_search_jobs_langchain_tool_invoke() -> None:
    payload = {"count": 1, "results": [_sample_raw_job(job_id="3001")]}

    with respx.mock(assert_all_called=True) as mock:
        mock.get("https://api.adzuna.com/v1/api/jobs/in/search/1").mock(
            return_value=httpx.Response(200, json=payload)
        )
        result = search_jobs.invoke(
            {
                "query": "Data Analyst",
                "location": "Bangalore",
                "max_days_old": 30,
                "page": 1,
                "country_code": "in",
                "save_raw": False,
            }
        )

    assert result["ok"] is True
    assert result["postings"][0]["id"] == "3001"
