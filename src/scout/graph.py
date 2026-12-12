"""LangGraph StateGraph assembly and checkpointer compilation."""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from scout.nodes import (
    aggregate_analysis_node,
    apply_answers_node,
    ask_user_node,
    broaden_search_node,
    check_clarity_node,
    dedupe_node,
    extract_batch_node,
    fetch_node,
    intake_node,
    plan_search_node,
    prepare_analysis_node,
    route_after_clarity,
    route_after_dedupe,
    route_to_batches,
    write_brief_node,
)
from scout.state import ScoutState


def build_graph(checkpointer=None, store=None):
    """Build and compile the Talent Market Scout StateGraph."""
    builder = StateGraph(ScoutState)

    builder.add_node("intake", intake_node)
    builder.add_node("check_clarity", check_clarity_node)
    builder.add_node("ask_user", ask_user_node)
    builder.add_node("apply_answers", apply_answers_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("fetch", fetch_node)
    builder.add_node("dedupe", dedupe_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("prepare_analysis", prepare_analysis_node)
    builder.add_node("extract_batch", extract_batch_node)
    builder.add_node("aggregate_analysis", aggregate_analysis_node)
    builder.add_node("write_brief", write_brief_node)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "check_clarity")
    builder.add_conditional_edges(
        "check_clarity",
        route_after_clarity,
        {
            "ask_user": "ask_user",
            "plan_search": "plan_search",
        },
    )
    builder.add_edge("ask_user", "apply_answers")
    builder.add_edge("apply_answers", "plan_search")
    builder.add_edge("plan_search", "fetch")
    builder.add_edge("fetch", "dedupe")
    builder.add_conditional_edges(
        "dedupe",
        route_after_dedupe,
        {
            "broaden_search": "broaden_search",
            "analyse": "prepare_analysis",
        },
    )
    builder.add_edge("broaden_search", "fetch")
    builder.add_conditional_edges(
        "prepare_analysis",
        route_to_batches,
        ["extract_batch", "aggregate_analysis"],
    )
    builder.add_edge("extract_batch", "aggregate_analysis")
    builder.add_edge("aggregate_analysis", "write_brief")
    builder.add_edge("write_brief", END)

    memory = checkpointer if checkpointer is not None else MemorySaver()
    memory_store = store if store is not None else InMemoryStore()
    return builder.compile(checkpointer=memory, store=memory_store)
