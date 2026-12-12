"""LangGraph state definition for the Talent Market Scout Agent."""

import operator
from typing import Annotated, Any, Optional, TypedDict


def _merge_postings(existing: list[dict[str, Any]], incoming: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reducer that accumulates postings or replaces them when incoming starts with '__reset__'."""
    if incoming and incoming[0].get("__reset__"):
        return [item for item in incoming if not item.get("__reset__")]
    return existing + incoming


def _merge_batch_extractions(
    existing: list[dict[str, Any]], incoming: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Reducer that accumulates batch entity extractions or replaces on '__reset__'."""
    if incoming and incoming[0].get("__reset__"):
        return [item for item in incoming if not item.get("__reset__")]
    return existing + incoming


class ScoutState(TypedDict, total=False):
    raw_request: str
    user_id: Optional[str]
    role: Optional[str]
    location: Optional[str]
    seniority: Optional[str]
    work_mode: Optional[str]
    currency: str
    clarifying_questions: list[str]
    clarification_answers: Optional[Any]
    clarification_done: bool
    search_plan: Optional[dict[str, Any]]
    postings: Annotated[list[dict[str, Any]], _merge_postings]
    fetch_attempts: int
    save_raw: bool
    raw_save_dir: Optional[str]
    batch_extractions: Annotated[list[dict[str, Any]], _merge_batch_extractions]
    analysis_results: Optional[dict[str, Any]]
    output_dir: Optional[str]
    brief: Optional[dict[str, Any]]
    run_notes: Annotated[list[str], operator.add]
    status: str
