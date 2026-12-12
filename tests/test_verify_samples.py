"""Integration test running scripts/verify_brief.py against the saved Phase 8 samples."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.verify_brief import DEFAULT_SAMPLE_DIRS, main  # noqa: E402


def test_verify_brief_passes_on_both_sample_runs() -> None:
    for sample_dir in DEFAULT_SAMPLE_DIRS:
        assert sample_dir.exists(), f"Missing sample run directory: {sample_dir}"
    exit_code = main([])
    assert exit_code == 0
