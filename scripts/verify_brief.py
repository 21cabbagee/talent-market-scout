"""Independently recompute headline metrics from raw Adzuna snapshots and verify brief.json."""

import json
import re
import sys
from pathlib import Path
from typing import Any

from scout.analysis import compute_market_stats
from scout.schemas import MarketBrief
from scout.tools import COUNTRY_CURRENCY_MAP, dedupe_postings, normalize_adzuna_job

DEFAULT_SAMPLE_DIRS = [
    Path("samples/run1_clear_data_analyst_bangalore"),
    Path("samples/run2_ambiguous_engineer_texas"),
]

DOMAIN_TO_COUNTRY = {
    "adzuna.in": "in",
    "adzuna.com": "us",
    "adzuna.co.uk": "gb",
    "adzuna.ca": "ca",
    "adzuna.com.au": "au",
    "adzuna.de": "de",
    "adzuna.fr": "fr",
    "adzuna.nl": "nl",
    "adzuna.sg": "sg",
}

CURRENCY_TO_COUNTRY = {
    "INR": "in",
    "USD": "us",
    "GBP": "gb",
    "CAD": "ca",
    "AUD": "au",
    "SGD": "sg",
}

_NUMBER_RE = re.compile(r"\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?")


def _infer_country_code(raw_results: list[dict[str, Any]], brief_data: dict[str, Any]) -> str:
    for item in raw_results:
        url = str(item.get("redirect_url") or "").lower()
        for domain, cc in DOMAIN_TO_COUNTRY.items():
            if domain in url:
                return cc
    text_blob = " ".join(
        [
            str(brief_data.get("recommendations", {}).get("salary_band", "")),
            str(brief_data.get("summary", "")),
        ]
    ).upper()
    for curr, cc in CURRENCY_TO_COUNTRY.items():
        if curr in text_blob:
            return cc
    return "in"


def _infer_target_currency(brief_data: dict[str, Any], country_code: str) -> str:
    salary_band = str(brief_data.get("recommendations", {}).get("salary_band", "")).upper()
    for curr in ("INR", "USD", "GBP", "EUR", "CAD", "AUD", "SGD"):
        if curr in salary_band:
            return curr
    return COUNTRY_CURRENCY_MAP.get(country_code, "INR")


def _extract_numbers(text: str) -> list[float]:
    return [float(tok.replace(",", "")) for tok in _NUMBER_RE.findall(text or "")]


def verify_sample_dir(sample_dir: Path) -> dict[str, Any]:
    """Verify brief.json against raw/*.json in sample_dir; raise AssertionError on mismatch."""
    brief_path = sample_dir / "brief.json"
    raw_dir = sample_dir / "raw"
    assert brief_path.exists(), f"Missing {brief_path}"
    raw_files = sorted(raw_dir.glob("*.json"))
    assert raw_files, f"No raw JSON snapshots found in {raw_dir}"

    brief_data = json.loads(brief_path.read_text(encoding="utf-8"))
    brief = MarketBrief.model_validate(brief_data)

    raw_results: list[dict[str, Any]] = []
    for raw_file in raw_files:
        payload = json.loads(raw_file.read_text(encoding="utf-8"))
        raw_results.extend(payload.get("results") or [])

    country_code = _infer_country_code(raw_results, brief_data)
    target_currency = _infer_target_currency(brief_data, country_code)

    normalized = [
        normalize_adzuna_job(item, country_code=country_code)
        for item in raw_results
    ]
    deduped = dedupe_postings(normalized)
    recomputed = compute_market_stats(
        postings=deduped,
        extractions=[],
        target_currency=target_currency,
    )

    recomputed_total = recomputed["total_postings"]
    assert brief.run_notes.postings_analysed == recomputed_total, (
        f"{sample_dir}: brief postings_analysed={brief.run_notes.postings_analysed} "
        f"!= recomputed={recomputed_total}"
    )

    for insight in brief.insights:
        assert insight.supporting_postings <= recomputed_total, (
            f"{sample_dir}: insight supporting_postings={insight.supporting_postings} "
            f"> recomputed_total={recomputed_total}"
        )

    comp = recomputed["compensation"]
    salary_band = brief.recommendations.salary_band
    if comp["disclosed_count"] == 0:
        assert "not disclosed" in salary_band.lower(), (
            f"{sample_dir}: expected 'Not disclosed' in salary_band when disclosed_count==0, got {salary_band!r}"
        )
    else:
        band_nums = _extract_numbers(salary_band)
        for label, key in (("P25", "p25_annual"), ("median", "median_annual"), ("P75", "p75_annual")):
            target_val = float(comp[key])
            assert any(abs(num - target_val) <= 1.0 for num in band_nums), (
                f"{sample_dir}: recomputed {label}={target_val} missing from salary_band={salary_band!r}"
            )

    return {
        "sample_dir": str(sample_dir),
        "raw_files": len(raw_files),
        "raw_results": len(raw_results),
        "country_code": country_code,
        "currency": target_currency,
        "recomputed_total": recomputed_total,
        "disclosed_count": comp["disclosed_count"],
        "disclosure_rate_pct": comp["disclosure_rate_pct"],
        "p25_annual": comp["p25_annual"],
        "median_annual": comp["median_annual"],
        "p75_annual": comp["p75_annual"],
        "top_employers": recomputed["top_employers"],
    }


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    dirs = [Path(a) for a in args] if args else DEFAULT_SAMPLE_DIRS
    for sample_dir in dirs:
        report = verify_sample_dir(sample_dir)
        print(f"=== Verified: {report['sample_dir']} ===")
        print(f"  Raw files: {report['raw_files']} ({report['raw_results']} raw results)")
        print(f"  Country / Currency: {report['country_code']} / {report['currency']}")
        print(f"  Deduplicated postings (matches brief.json): {report['recomputed_total']}")
        print(
            f"  Disclosed salaries: {report['disclosed_count']} "
            f"({report['disclosure_rate_pct']}%)"
        )
        print(
            f"  Compensation (annual {report['currency']}): "
            f"P25={report['p25_annual']}, Median={report['median_annual']}, P75={report['p75_annual']}"
        )
        print(f"  Top employers (raw): {report['top_employers']}")
    print("ALL BRIEF VERIFICATIONS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
