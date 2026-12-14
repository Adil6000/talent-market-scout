from typing import List, Union
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore
from langgraph.types import Send

from agent.nodes import (
    analyze_batch_node,
    approve_plan_node,
    broaden_search_node,
    clarify_node,
    compute_metrics_node,
    fetch_postings_node,
    generate_brief_node,
    intake_node,
    plan_search_node,
)
from agent.state import ScoutState

MIN_POSTINGS_THRESHOLD = 15
BATCH_SIZE = 35


def route_after_intake(state: ScoutState) -> str:
    """Decision 1: Is the request clear?"""
    return "plan_search" if state.get("is_clear") else "clarify"


def route_after_fetch(state: ScoutState) -> Union[str, List[Send]]:
    """Decision 2: Enough postings? If not, retry up to 2 times. Otherwise fan out parallel batches."""
    postings = state.get("postings", [])
    retries = state.get("retry_count", 0)

    if len(postings) < MIN_POSTINGS_THRESHOLD and retries < 2:
        return "broaden_search"

    if not postings:
        return "compute_metrics"

    # Fan out batches in parallel using LangGraph Send API
    sends = []
    target_role = state["search_plan"]["normalized_role"]
    for i in range(0, len(postings), BATCH_SIZE):
        sends.append(
            Send(
                "analyze_batch",
                {
                    "target_role": target_role,
                    "batch_postings": postings[i : i + BATCH_SIZE],
                },
            )
        )
    return sends


def build_graph():
    builder = StateGraph(ScoutState)

    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("approve_plan", approve_plan_node)
    builder.add_node("fetch_postings", fetch_postings_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("analyze_batch", analyze_batch_node)
    builder.add_node("compute_metrics", compute_metrics_node)
    builder.add_node("generate_brief", generate_brief_node)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify", "plan_search")
    builder.add_edge("plan_search", "approve_plan")
    builder.add_edge("approve_plan", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        ["broaden_search", "analyze_batch", "compute_metrics"],
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_edge("analyze_batch", "compute_metrics")
    builder.add_edge("compute_metrics", "generate_brief")
    builder.add_edge("generate_brief", END)

    checkpointer = InMemorySaver()
    store = InMemoryStore()
    return builder.compile(checkpointer=checkpointer, store=store)


scout_graph = build_graph()