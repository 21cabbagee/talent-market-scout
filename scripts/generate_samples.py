"""Execute two live end-to-end sample runs and save briefs, logs, and raw Adzuna snapshots."""

import json
from pathlib import Path
from typing import Any

from langgraph.types import Command

from scout.graph import build_graph


def _extract_interrupt_questions(graph: Any, config: dict[str, Any]) -> list[str]:
    snapshot = graph.get_state(config)
    for task in snapshot.tasks:
        if task.interrupts:
            payload = task.interrupts[0].value
            if isinstance(payload, dict) and "questions" in payload:
                return list(payload["questions"] or [])
    return []


def run_sample_1(graph: Any) -> dict[str, Any]:
    run1_dir = Path("samples/run1_clear_data_analyst_bangalore")
    raw_dir = run1_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for stale in raw_dir.glob("*.json"):
        stale.unlink()

    config = {"configurable": {"thread_id": "sample-run-1"}}
    result = graph.invoke(
        {
            "raw_request": "Data Analyst, Bangalore",
            "save_raw": True,
            "raw_save_dir": str(raw_dir),
            "output_dir": str(run1_dir),
        },
        config=config,
    )

    snapshot = graph.get_state(config)
    assert snapshot.next == (), f"Run 1 unexpectedly paused at {snapshot.next}"
    brief = result["brief"]
    assert not brief["run_notes"]["questions_asked"], "Run 1 should not ask clarifying questions"

    raw_files = sorted(p.name for p in raw_dir.glob("*.json"))
    assert raw_files, "Run 1 should save at least one raw Adzuna JSON file"

    log_lines = [
        "=== Talent Market Scout — Run 1 (Clear Request) ===",
        "Input: Data Analyst, Bangalore",
        "Questions asked: none",
        f"Status: {result.get('status')}",
        f"Role: {result.get('role')}",
        f"Location: {result.get('location')}",
        f"Currency: {result.get('currency')}",
        f"Fetch attempts: {result.get('fetch_attempts', 0)}",
        f"Postings analysed: {brief['run_notes']['postings_analysed']}",
        f"Hiring outlook: {brief['hiring_outlook']}",
        f"Raw files saved: {', '.join(raw_files)}",
        "",
        "Run notes:",
    ]
    for note in result.get("run_notes") or []:
        log_lines.append(f"- {note}")

    (run1_dir / "run_log.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    print(f"[Run 1] Completed: {brief['run_notes']['postings_analysed']} postings, raw files={len(raw_files)}")
    return result


def run_sample_2(graph: Any) -> dict[str, Any]:
    run2_dir = Path("samples/run2_ambiguous_engineer_texas")
    raw_dir = run2_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for stale in raw_dir.glob("*.json"):
        stale.unlink()

    config = {"configurable": {"thread_id": "sample-run-2"}}
    graph.invoke(
        {
            "raw_request": "Engineer, Texas",
            "save_raw": True,
            "raw_save_dir": str(raw_dir),
            "output_dir": str(run2_dir),
        },
        config=config,
    )

    snapshot = graph.get_state(config)
    assert snapshot.next == ("ask_user",), f"Run 2 expected pause at ask_user, got {snapshot.next}"
    questions = _extract_interrupt_questions(graph, config)
    assert 1 <= len(questions) <= 3, f"Expected 1-3 clarifying questions, got {questions}"

    answer = "Senior Backend Software Engineer in Austin, Texas, paid in USD"
    (run2_dir / "questions.json").write_text(
        json.dumps({"questions": questions, "answer": answer}, indent=2),
        encoding="utf-8",
    )

    result = graph.invoke(Command(resume=answer), config=config)
    snapshot_after = graph.get_state(config)
    assert snapshot_after.next == (), f"Run 2 did not finish after resume: {snapshot_after.next}"

    brief = result["brief"]
    raw_files = sorted(p.name for p in raw_dir.glob("*.json"))
    assert raw_files, "Run 2 should save at least one raw Adzuna JSON file"

    print(
        f"[Run 2] Completed after {len(questions)} question(s): "
        f"{brief['run_notes']['postings_analysed']} postings, currency={result.get('currency')}, raw files={len(raw_files)}"
    )
    return result


def main() -> None:
    graph = build_graph()
    run_sample_1(graph)
    run_sample_2(graph)


if __name__ == "__main__":
    main()
