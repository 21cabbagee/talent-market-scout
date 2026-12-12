"""Minimal Streamlit UI for Talent Market Scout with LangGraph interrupt() and Store memory."""

import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

import streamlit as st
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from streamlit.runtime import exists as streamlit_runtime_exists

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _load_streamlit_secrets() -> None:
    """Copy configured keys from st.secrets into os.environ before scout.config loads."""
    secret_keys = (
        "GOOGLE_API_KEY",
        "ADZUNA_APP_ID",
        "ADZUNA_APP_KEY",
        "GEMINI_MODEL",
        "GEMINI_FALLBACK_MODEL",
    )
    try:
        secrets = st.secrets
        for key in secret_keys:
            if key in secrets and str(secrets[key]).strip():
                os.environ.setdefault(key, str(secrets[key]).strip())
    except Exception:  # noqa: BLE001
        pass


_load_streamlit_secrets()

from scout.brief import DEMAND_ONLY_CAVEAT, render_brief_markdown  # noqa: E402
from scout.graph import build_graph  # noqa: E402
from scout.schemas import MarketBrief  # noqa: E402


def _init_session_state() -> None:
    if "checkpointer" not in st.session_state:
        st.session_state.checkpointer = MemorySaver()
    if "store" not in st.session_state:
        st.session_state.store = InMemoryStore()
    if "graph" not in st.session_state:
        st.session_state.graph = build_graph(
            checkpointer=st.session_state.checkpointer,
            store=st.session_state.store,
        )
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = None
    if "pending_questions" not in st.session_state:
        st.session_state.pending_questions = []
    if "last_result" not in st.session_state:
        st.session_state.last_result = None


def _extract_interrupt_questions(graph: Any, config: dict[str, Any]) -> list[str]:
    snapshot = graph.get_state(config)
    for task in snapshot.tasks:
        if task.interrupts:
            payload = task.interrupts[0].value
            if isinstance(payload, dict) and "questions" in payload:
                return list(payload["questions"] or [])
    return []


def _render_brief(result: dict[str, Any]) -> None:
    brief_dict = result.get("brief")
    if not brief_dict:
        return

    brief = MarketBrief.model_validate(brief_dict)
    markdown_text = render_brief_markdown(brief)

    st.subheader(f"Talent Market Brief: {brief.role} ({brief.location})")
    st.markdown(f"**Summary:** {brief.summary}")

    col1, col2 = st.columns(2)
    col1.metric("Postings Analysed", brief.run_notes.postings_analysed)
    col2.metric("Hiring Outlook", brief.hiring_outlook.value)

    st.markdown("### Key Insights")
    for insight in brief.insights:
        st.markdown(
            f"- **[{insight.confidence}] ({insight.supporting_postings} postings):** {insight.finding}"
        )

    st.markdown("### Recommendations")
    st.markdown(f"- **Suggested Job Title:** {brief.recommendations.suggested_job_title}")
    st.markdown(f"- **Target Salary Band:** {brief.recommendations.salary_band}")
    skills = ", ".join(brief.recommendations.top_skills_to_lead_with) or "None identified"
    st.markdown(f"- **Top Skills to Lead With:** {skills}")

    st.markdown("### Hiring Outlook")
    st.info(f"**{brief.hiring_outlook.value}** — {brief.outlook_reason}\n\n*{DEMAND_ONLY_CAVEAT}*")

    with st.expander("Run Notes & Audit Trail"):
        st.write("**Questions Asked:**", brief.run_notes.questions_asked or ["None"])
        st.write("**Answers Given:**", brief.run_notes.answers_given or ["None"])
        st.write("**Assumptions & Methodology:**")
        for assumption in brief.run_notes.assumptions_made:
            st.markdown(f"- {assumption}")

    dl_col1, dl_col2 = st.columns(2)
    dl_col1.download_button(
        label="Download brief.json",
        data=json.dumps(brief_dict, indent=2),
        file_name="brief.json",
        mime="application/json",
    )
    dl_col2.download_button(
        label="Download brief.md",
        data=markdown_text,
        file_name="brief.md",
        mime="text/markdown",
    )


def main() -> None:
    st.set_page_config(page_title="Talent Market Scout", layout="wide")
    st.title("Talent Market Scout")
    st.caption("LangGraph hiring market intelligence with human-in-the-loop clarification and Store memory.")

    _init_session_state()
    graph = st.session_state.graph

    with st.form("scout_request_form"):
        raw_request = st.text_input(
            "Hiring Request",
            placeholder="e.g. Data Analyst, Bangalore or Engineer, Texas",
        )
        user_id = st.text_input(
            "User ID (optional, for cross-run currency memory)",
            value="default_user",
        )
        submitted = st.form_submit_button("Run Market Scout")

    if submitted and raw_request.strip():
        thread_id = f"ui-{uuid.uuid4().hex[:8]}"
        st.session_state.thread_id = thread_id
        st.session_state.pending_questions = []
        st.session_state.last_result = None

        config = {"configurable": {"thread_id": thread_id}}
        with st.spinner("Running Talent Market Scout..."):
            out = graph.invoke(
                {
                    "raw_request": raw_request.strip(),
                    "user_id": user_id.strip() or "default_user",
                },
                config=config,
            )

        questions = _extract_interrupt_questions(graph, config)
        if questions:
            st.session_state.pending_questions = questions
        else:
            st.session_state.last_result = out

    if st.session_state.pending_questions and st.session_state.thread_id:
        st.warning("Clarification needed before searching live postings:")
        for idx, q in enumerate(st.session_state.pending_questions, start=1):
            st.markdown(f"{idx}. {q}")

        with st.form("clarify_resume_form"):
            user_answer = st.text_input(
                "Your Clarification",
                placeholder="e.g. Senior Backend Software Engineer in Austin, Texas, paid in USD",
            )
            resumed = st.form_submit_button("Submit Clarification")

        if resumed:
            config = {"configurable": {"thread_id": st.session_state.thread_id}}
            with st.spinner("Resuming search and generating brief..."):
                out = graph.invoke(Command(resume=user_answer.strip()), config=config)
            st.session_state.pending_questions = []
            st.session_state.last_result = out

    if st.session_state.last_result:
        _render_brief(st.session_state.last_result)


if __name__ == "__main__" and streamlit_runtime_exists():
    main()
