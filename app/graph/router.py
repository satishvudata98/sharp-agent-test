"""Routing functions for the LangGraph support graph."""

from __future__ import annotations

from app.config.settings import get_settings
from app.schemas.models import IntentEnum, SupportGraphState


def route_from_intent(state: SupportGraphState) -> str:
    """Decide the next node after intent classification."""
    intent = state.get("intent")
    confidence = state.get("intent_confidence", 1.0)
    threshold = get_settings().intent_confidence_threshold

    if confidence < threshold or intent is None or intent == IntentEnum.ESCALATE:
        return "escalation_node"

    routing: dict[IntentEnum, str] = {
        IntentEnum.TECHNICAL: "product_node",
        IntentEnum.GENERAL: "product_node",
        IntentEnum.WARRANTY: "warranty_node",
        IntentEnum.SPARE_PARTS: "inventory_node",
        IntentEnum.INSTALLATION: "scheduling_node",
    }
    return routing.get(intent, "escalation_node")


def route_to_response(state: SupportGraphState) -> str:
    """All terminal branches converge to the response node."""
    return "response_node"
