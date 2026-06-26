"""Builds and returns the compiled LangGraph support graph."""

from __future__ import annotations

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from app.schemas.models import SupportGraphState
from app.graph.nodes import (
    intent_node,
    product_node,
    warranty_node,
    inventory_node,
    scheduling_node,
    escalation_node,
    response_node,
)
from app.graph.router import route_from_intent, route_to_response


def build_graph():
    """Build and compile the Sharp India support StateGraph."""
    builder = StateGraph(SupportGraphState)

    # Register nodes
    builder.add_node("intent_node", intent_node)
    builder.add_node("product_node", product_node)
    builder.add_node("warranty_node", warranty_node)
    builder.add_node("inventory_node", inventory_node)
    builder.add_node("scheduling_node", scheduling_node)
    builder.add_node("escalation_node", escalation_node)
    builder.add_node("response_node", response_node)

    # Entry point
    builder.add_edge(START, "intent_node")

    # Intent → routing
    builder.add_conditional_edges(
        "intent_node",
        route_from_intent,
        {
            "product_node": "product_node",
            "warranty_node": "warranty_node",
            "inventory_node": "inventory_node",
            "scheduling_node": "scheduling_node",
            "escalation_node": "escalation_node",
        },
    )

    # All branches → response
    for node in ("product_node", "warranty_node", "inventory_node", "scheduling_node", "escalation_node"):
        builder.add_edge(node, "response_node")

    # Response → END
    builder.add_edge("response_node", END)

    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)


# Singleton graph instance (built once at module load)
_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph
