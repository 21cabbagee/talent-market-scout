"""Adzuna Jobs API client, LangChain @tool wrapper, and deduplication utilities."""

import json
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

import httpx
from langchain_core.tools import tool

from scout.config import settings
from scout.schemas import Posting

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
MAX_RESULTS_PER_PAGE = 50
DEFAULT_TIMEOUT_SECONDS = 10.0
MAX_RETRIES = 3

_RAW_SAVE_DIR_OVERRIDE: ContextVar[Optional[Path]] = ContextVar(
    "raw_save_dir_override", default=None
)


@contextmanager
def use_raw_save_dir(save_dir: Optional[Path]) -> Iterator[None]:
    """Temporarily route save_raw=True payloads to a specific directory within the current context."""
    token = _RAW_SAVE_DIR_OVERRIDE.set(save_dir)
    try:
        yield
    finally:
        _RAW_SAVE_DIR_OVERRIDE.reset(token)

COUNTRY_CURRENCY_MAP = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
    "sg": "SGD",
}


def _normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for fuzzy deduplication."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_adzuna_job(raw_job: dict[str, Any], country_code: str = "in") -> dict[str, Any]:
    """Convert a raw Adzuna result object into a validated Posting dict."""
    company_obj = raw_job.get("company") or {}
    company_name = (
        company_obj.get("display_name")
        if isinstance(company_obj, dict)
        else str(company_obj)
    ) or "Unknown"

    location_obj = raw_job.get("location") or {}
    location_name = (
        location_obj.get("display_name")
        if isinstance(location_obj, dict)
        else str(location_obj)
    ) or "Unknown"

    raw_predicted = raw_job.get("salary_is_predicted", "0")
    is_predicted = str(raw_predicted).strip().lower() in {"1", "true", "yes"}

    sal_min = raw_job.get("salary_min")
    sal_max = raw_job.get("salary_max")

    if sal_max is not None:
        period = "hour" if float(sal_max) < 500 else "year"
    elif sal_min is not None:
        period = "hour" if float(sal_min) < 500 else "year"
    else:
        period = "unknown"

    currency = COUNTRY_CURRENCY_MAP.get(country_code.lower(), "INR")

    return Posting(
        id=str(raw_job.get("id", "")),
        title=str(raw_job.get("title", "")).strip(),
        company=company_name.strip(),
        location=location_name.strip(),
        created=raw_job.get("created"),
        description=str(raw_job.get("description", "")).strip(),
        salary_min=float(sal_min) if sal_min is not None else None,
        salary_max=float(sal_max) if sal_max is not None else None,
        salary_is_predicted=is_predicted,
        currency=currency,
        salary_period=period,
        redirect_url=raw_job.get("redirect_url"),
    ).model_dump()


def dedupe_postings(postings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate postings by Adzuna ID first, then by normalized (title, company, location)."""
    seen_ids: set[str] = set()
    seen_fingerprints: set[tuple[str, str, str]] = set()
    deduped: list[dict[str, Any]] = []

    for item in postings:
        job_id = str(item.get("id") or "").strip()
        if job_id and job_id in seen_ids:
            continue

        fingerprint = (
            _normalize_text(item.get("title", "")),
            _normalize_text(item.get("company", "")),
            _normalize_text(item.get("location", "")),
        )
        if any(fingerprint) and fingerprint in seen_fingerprints:
            continue

        if job_id:
            seen_ids.add(job_id)
        if any(fingerprint):
            seen_fingerprints.add(fingerprint)
        deduped.append(item)

    return deduped


def _save_raw_payload(
    payload: dict[str, Any],
    query: str,
    location: str,
    page: int,
    save_dir: Optional[Path] = None,
) -> None:
    """Persist raw Adzuna JSON response to samples/raw/ (or custom directory)."""
    target_dir = save_dir or Path("samples/raw")
    target_dir.mkdir(parents=True, exist_ok=True)
    slug_q = re.sub(r"[^a-z0-9]+", "_", query.lower()).strip("_") or "query"
    slug_l = re.sub(r"[^a-z0-9]+", "_", location.lower()).strip("_") or "loc"
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    filepath = target_dir / f"adzuna_{slug_q}_{slug_l}_p{page}_{ts}.json"
    filepath.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def fetch_adzuna_jobs(
    query: str,
    location: str,
    max_days_old: int = 30,
    page: int = 1,
    country_code: str = "in",
    save_raw: bool = False,
    raw_save_dir: Optional[Path] = None,
    backoff_base: float = 1.0,
) -> dict[str, Any]:
    """Core Adzuna API fetcher with timeout, exponential backoff on 429/5xx, and safe error dicts."""
    if not settings.adzuna_app_id or not settings.adzuna_app_key:
        return {
            "ok": False,
            "postings": [],
            "total_available": 0,
            "error": "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in environment.",
        }

    cc = (country_code or "in").strip().lower()
    page_num = max(1, int(page))
    url = f"{ADZUNA_BASE_URL}/{cc}/search/{page_num}"
    params: dict[str, Any] = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "results_per_page": MAX_RESULTS_PER_PAGE,
        "what": query,
        "where": location,
        "max_days_old": max(1, int(max_days_old)),
        "content-type": "application/json",
    }

    last_error = "Unknown error"
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with httpx.Client(timeout=DEFAULT_TIMEOUT_SECONDS) as client:
                response = client.get(url, params=params, headers={"Accept": "application/json"})

            if response.status_code == 200:
                data = response.json()
                if save_raw:
                    effective_dir = raw_save_dir or _RAW_SAVE_DIR_OVERRIDE.get()
                    _save_raw_payload(data, query, location, page_num, save_dir=effective_dir)
                raw_results = data.get("results", [])
                normalized = [
                    normalize_adzuna_job(item, country_code=cc)
                    for item in raw_results
                ]
                return {
                    "ok": True,
                    "postings": normalized,
                    "total_available": data.get("count", len(normalized)),
                    "error": None,
                }

            if response.status_code == 429 or 500 <= response.status_code < 600:
                last_error = f"Adzuna HTTP {response.status_code} on attempt {attempt}/{MAX_RETRIES}"
                if attempt < MAX_RETRIES:
                    time.sleep(backoff_base * (2 ** (attempt - 1)))
                    continue
                return {"ok": False, "postings": [], "total_available": 0, "error": last_error}

            return {
                "ok": False,
                "postings": [],
                "total_available": 0,
                "error": f"Adzuna HTTP {response.status_code}: {response.text[:200]}",
            }

        except httpx.TimeoutException:
            last_error = f"Adzuna request timed out after {DEFAULT_TIMEOUT_SECONDS}s (attempt {attempt}/{MAX_RETRIES})"
            if attempt < MAX_RETRIES:
                time.sleep(backoff_base * (2 ** (attempt - 1)))
                continue
        except httpx.RequestError as exc:
            last_error = f"Adzuna network error: {exc}"
            if attempt < MAX_RETRIES:
                time.sleep(backoff_base * (2 ** (attempt - 1)))
                continue
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "postings": [],
                "total_available": 0,
                "error": f"Unexpected error parsing Adzuna response: {exc}",
            }

    return {"ok": False, "postings": [], "total_available": 0, "error": last_error}


@tool
def search_jobs(
    query: str,
    location: str,
    max_days_old: int = 30,
    page: int = 1,
    country_code: str = "in",
    save_raw: bool = False,
) -> dict[str, Any]:
    """Search active job postings on Adzuna for a job title query and location."""
    return fetch_adzuna_jobs(
        query=query,
        location=location,
        max_days_old=max_days_old,
        page=page,
        country_code=country_code,
        save_raw=save_raw,
    )