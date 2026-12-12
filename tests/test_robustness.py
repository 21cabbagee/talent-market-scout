"""Pytest suite verifying all 9 Phase 7 robustness scenarios end-to-end."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_robustness import run_all_cases  # noqa: E402
from scout.brief import DEMAND_ONLY_CAVEAT  # noqa: E402
from scout.schemas import MarketBrief  # noqa: E402

EXPECTED_CASES = [
    "0_postings",
    "3_postings",
    "250_postings",
    "no_salary_at_all",
    "mixed_hourly_and_annual",
    "adzuna_429_then_succeeds",
    "adzuna_timeout",
    "vague_answer_anywhere",
    "llm_invalid_json_once",
]


def test_all_nine_robustness_cases_pass_and_write_artifacts(tmp_path: Path) -> None:
    results = run_all_cases(output_root=tmp_path)

    assert [r["case"] for r in results] == EXPECTED_CASES
    for entry in results:
        assert entry["status"] == "completed"
        json_path = Path(entry["json_path"])
        md_path = Path(entry["md_path"])
        assert json_path.exists()
        assert md_path.exists()

        parsed = MarketBrief.model_validate(json.loads(json_path.read_text(encoding="utf-8")))
        assert parsed.role
        assert parsed.location
        assert DEMAND_ONLY_CAVEAT in md_path.read_text(encoding="utf-8")
