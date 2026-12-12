"""LangGraph StateGraph assembly and checkpointer compilation."""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from scout.nodes import (
    apply_answers_node,
    ask_user_node,
    check_clarity_node,
    intake_node,
    plan_search_stub_node,
    route_after_clarity,
)
from scout.state import ScoutState


def build_graph(checkpointer=None):
    """Build and compile the Talent Market Scout StateGraph."""
    builder = StateGraph(ScoutState)

    builder.add_node("intake", intake_node)
    builder.add_node("check_clarity", check_clarity_node)
    builder.add_node("ask_user", ask_user_node)
    builder.add_node("apply_answers", apply_answers_node)
    builder.add_node("plan_search", plan_search_stub_node)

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
    builder.add_edge("plan_search", END)

    memory = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=memory)
