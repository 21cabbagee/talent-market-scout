"""Batched LLM entity/skill extraction and deterministic Python market analytics."""

import math
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from scout.config import settings
from scout.schemas import BatchExtraction

BATCH_SIZE = 50
PARALLEL_THRESHOLD = 200
HOURS_PER_YEAR = 2000

FX_TO_INR: dict[str, float] = {
    "INR": 1.0,
    "USD": 84.0,
    "GBP": 107.0,
    "EUR": 91.0,
    "CAD": 61.0,
    "AUD": 55.0,
    "SGD": 63.0,
}

SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "py": "Python",
    "python": "Python",
    "python3": "Python",
    "sql": "SQL",
    "tableau": "Tableau",
    "excel": "Excel",
    "docker": "Docker",
    "spark": "Spark",
    "pandas": "Pandas",
    "git": "Git",
    "java": "Java",
    "golang": "Go",
}

EXTRACTION_SYSTEM_PROMPT = """You are a precise data extraction engine for job postings.
For EVERY posting in the input batch, return a PostingExtraction entry with:
- posting_id: exact ID string from the input posting
- canonical_employer: normalized employer name (strip legal suffixes like Pvt Ltd / Inc / LLC when appropriate; use "Unknown" if missing)
- skills: list of explicit technical, tool, and domain skills requested in the title/description (keep skill names concise, e.g. "Python", "SQL", "Power BI", "AWS").
Do not invent skills that are not present in the posting."""


def chunk_postings(
    postings: list[dict[str, Any]], batch_size: int = BATCH_SIZE
) -> list[list[dict[str, Any]]]:
    """Split postings into sequential chunks of at most batch_size items."""
    size = max(1, int(batch_size))
    return [postings[i : i + size] for i in range(0, len(postings), size)]


def normalize_skill(raw_skill: str) -> str:
    """Canonicalize spelling/casing variants via SKILL_ALIASES with clean title-case fallback."""
    cleaned = re.sub(r"\s+", " ", (raw_skill or "").strip())
    if not cleaned:
        return ""
    alias = SKILL_ALIASES.get(cleaned.lower())
    if alias:
        return alias
    if cleaned.islower() or (cleaned.isupper() and len(cleaned) > 5):
        return cleaned.title()
    return cleaned


def _fallback_extract_posting(posting: dict[str, Any]) -> dict[str, Any]:
    """Deterministic keyword-based skill and employer fallback when LLM extraction fails."""
    text = f"{posting.get('title', '')} {posting.get('description', '')}"
    found: list[str] = []
    seen: set[str] = set()
    for alias, canonical in SKILL_ALIASES.items():
        if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", text, flags=re.IGNORECASE):
            if canonical not in seen:
                seen.add(canonical)
                found.append(canonical)

    employer = str(posting.get("company") or "").strip() or "Unknown"
    return {
        "posting_id": str(posting.get("id") or ""),
        "canonical_employer": employer,
        "skills": found,
    }


def _invoke_structured(schema: type[BaseModel], messages: list[Any]) -> BaseModel:
    """Invoke Gemini structured output with one retry and fallback to GEMINI_FALLBACK_MODEL."""
    primary_llm = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key,
        temperature=0.0,
    ).with_structured_output(schema)
    try:
        return primary_llm.invoke(messages)
    except Exception as first_err:  # noqa: BLE001
        retry_messages = messages + [
            HumanMessage(
                content=(
                    f"Previous response failed schema validation ({first_err}). "
                    "Return valid JSON matching the exact schema."
                )
            )
        ]
        try:
            return primary_llm.invoke(retry_messages)
        except Exception:  # noqa: BLE001
            fallback_llm = ChatGoogleGenerativeAI(
                model=settings.gemini_fallback_model,
                google_api_key=settings.google_api_key,
                temperature=0.0,
            ).with_structured_output(schema)
            return fallback_llm.invoke(retry_messages)


def extract_batch_entities(
    batch_postings: list[dict[str, Any]],
    invoke_fn: Optional[Callable[[type[BaseModel], list[Any]], BaseModel]] = None,
) -> list[dict[str, Any]]:
    """Extract canonical employers and skills for a batch of up to 50 postings."""
    if not batch_postings:
        return []

    compact_rows = [
        {
            "posting_id": str(p.get("id") or ""),
            "title": str(p.get("title") or ""),
            "company": str(p.get("company") or "Unknown"),
            "description": str(p.get("description") or "")[:1200],
        }
        for p in batch_postings
    ]
    messages = [
        SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
        HumanMessage(content=f"Extract entities for these postings:\n{compact_rows}"),
    ]

    caller = invoke_fn or _invoke_structured
    extracted_by_id: dict[str, dict[str, Any]] = {}
    try:
        result = caller(BatchExtraction, messages)
        if isinstance(result, BatchExtraction):
            items = [item.model_dump() for item in result.extractions]
        elif isinstance(result, dict):
            items = list(result.get("extractions") or [])
        else:
            items = [item.model_dump() for item in getattr(result, "extractions", [])]
        for item in items:
            pid = str(item.get("posting_id") or "")
            if pid:
                extracted_by_id[pid] = item
    except Exception:  # noqa: BLE001
        extracted_by_id = {}

    merged: list[dict[str, Any]] = []
    for posting in batch_postings:
        pid = str(posting.get("id") or "")
        if pid in extracted_by_id:
            item = extracted_by_id[pid]
            employer = str(item.get("canonical_employer") or "").strip() or (
                str(posting.get("company") or "").strip() or "Unknown"
            )
            skills = [normalize_skill(s) for s in (item.get("skills") or []) if normalize_skill(s)]
            merged.append(
                {
                    "posting_id": pid,
                    "canonical_employer": employer,
                    "skills": skills,
                }
            )
        else:
            merged.append(_fallback_extract_posting(posting))
    return merged


def _parse_iso_datetime(value: Optional[str]) -> Optional[datetime]:
    if not value or not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _linear_percentile(sorted_vals: list[float], q: float) -> Optional[float]:
    """Compute linear-interpolated percentile (q in [0, 1]) from a non-empty sorted list."""
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    idx = q * (len(sorted_vals) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    frac = idx - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def compute_market_stats(
    postings: list[dict[str, Any]],
    extractions: list[dict[str, Any]],
    target_currency: str = "INR",
    reference_time: Optional[datetime] = None,
) -> dict[str, Any]:
    """Compute all demand, employer, compensation, and skill metrics deterministically in Python."""
    total_postings = len(postings)
    target = (target_currency or "INR").strip().upper()

    ref_dt = reference_time or datetime.now(timezone.utc)
    if ref_dt.tzinfo is None:
        ref_dt = ref_dt.replace(tzinfo=timezone.utc)

    extraction_by_id: dict[str, dict[str, Any]] = {}
    for ext in extractions:
        pid = str(ext.get("posting_id") or "")
        if pid:
            extraction_by_id[pid] = ext

    # 1. Median age in days
    ages: list[float] = []
    for posting in postings:
        created_dt = _parse_iso_datetime(posting.get("created"))
        if created_dt is not None:
            age_days = max(0.0, (ref_dt - created_dt).total_seconds() / 86400.0)
            ages.append(age_days)
    median_age_days = round(statistics.median(ages), 1) if ages else None

    # 2. Top 5 employers
    employer_counts: Counter[str] = Counter()
    for posting in postings:
        pid = str(posting.get("id") or "")
        ext = extraction_by_id.get(pid) or {}
        canonical = str(ext.get("canonical_employer") or "").strip()
        if canonical and canonical.lower() != "unknown":
            employer = canonical
        else:
            employer = str(posting.get("company") or "").strip() or "Unknown"
        employer_counts[employer] += 1

    top_employers = [
        {"employer": name, "count": count}
        for name, count in sorted(employer_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    ]

    # 3. Compensation statistics (strictly exclude predicted and incomplete bounds)
    assumptions: list[str] = [
        "Adzuna predicted salaries (salary_is_predicted=True) were treated as not disclosed and excluded from compensation statistics."
    ]
    annual_salaries: list[float] = []
    converted_hourly = False
    fx_rates_used: dict[str, float] = {}
    skipped_unknown_currency = False

    for posting in postings:
        sal_min = posting.get("salary_min")
        sal_max = posting.get("salary_max")
        if sal_min is None or sal_max is None:
            continue
        if bool(posting.get("salary_is_predicted", False)):
            continue

        midpoint = (float(sal_min) + float(sal_max)) / 2.0
        if posting.get("salary_period") == "hour":
            annual = midpoint * HOURS_PER_YEAR
            converted_hourly = True
        else:
            annual = midpoint

        src_currency = str(posting.get("currency") or target).strip().upper()
        if src_currency != target:
            if src_currency in FX_TO_INR and target in FX_TO_INR:
                rate = FX_TO_INR[src_currency] / FX_TO_INR[target]
                annual = annual * rate
                fx_rates_used[f"{src_currency}->{target}"] = round(rate, 4)
            else:
                skipped_unknown_currency = True
                continue

        annual_salaries.append(annual)

    if converted_hourly:
        assumptions.append(
            f"Hourly salaries (salary_period='hour') were annualized using {HOURS_PER_YEAR:,} hours/year."
        )
    if fx_rates_used:
        rates_str = ", ".join(f"{pair}={rate}" for pair, rate in sorted(fx_rates_used.items()))
        assumptions.append(
            f"Converted foreign-currency salaries to {target} using static FX table ({rates_str})."
        )
    if skipped_unknown_currency:
        assumptions.append(
            "Excluded postings with unsupported currency codes not present in FX_TO_INR."
        )

    annual_salaries.sort()
    disclosed_count = len(annual_salaries)
    disclosure_rate_pct = round(disclosed_count / total_postings * 100, 1) if total_postings else 0.0
    p25_val = _linear_percentile(annual_salaries, 0.25)
    median_val = _linear_percentile(annual_salaries, 0.50)
    p75_val = _linear_percentile(annual_salaries, 0.75)

    compensation = {
        "disclosed_count": disclosed_count,
        "disclosure_rate_pct": disclosure_rate_pct,
        "median_annual": round(median_val, 2) if median_val is not None else None,
        "p25_annual": round(p25_val, 2) if p25_val is not None else None,
        "p75_annual": round(p75_val, 2) if p75_val is not None else None,
        "currency": target,
        "period": "year",
    }

    # 4. Top 10 skills (deduplicated per posting)
    skill_counts: Counter[str] = Counter()
    for posting in postings:
        pid = str(posting.get("id") or "")
        ext = extraction_by_id.get(pid)
        raw_skills = list(ext.get("skills") or []) if ext is not None else _fallback_extract_posting(posting)["skills"]
        seen_for_posting: set[str] = set()
        for raw_skill in raw_skills:
            canonical_skill = normalize_skill(str(raw_skill))
            if canonical_skill and canonical_skill not in seen_for_posting:
                seen_for_posting.add(canonical_skill)
                skill_counts[canonical_skill] += 1

    top_skills = [
        {
            "skill": skill,
            "count": count,
            "share_pct": round(count / total_postings * 100, 1) if total_postings else 0.0,
        }
        for skill, count in sorted(skill_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    ]

    return {
        "total_postings": total_postings,
        "median_age_days": median_age_days,
        "top_employers": top_employers,
        "compensation": compensation,
        "top_skills": top_skills,
        "assumptions": assumptions,
    }
