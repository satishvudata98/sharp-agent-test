"""Graph routing tests — mock LLM calls to test path selection deterministically."""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.schemas.models import IntentEnum, IntentResult, SupportGraphState
from app.graph.nodes import intent_node, escalation_node
from app.graph.router import route_from_intent


def _make_state(**kwargs) -> SupportGraphState:
    base: SupportGraphState = {
        "customer_id": "C001",
        "thread_id": "T001",
        "message": "My AC is not cooling",
        "product_family": "AC",
        "retrieved_contexts": [],
        "errors": [],
        "escalated": False,
        "next_actions": [],
        "citations": [],
    }
    base.update(kwargs)
    return base


# ─── Intent node ───────────────────────────────────────────────────────────────

# Patch the symbol where it is *used* (app.graph.nodes), because nodes.py uses
# `from app.agents.intent import classify_intent` — the local binding will not
# see changes to the source module.
@patch("app.graph.nodes.classify_intent")
def test_intent_node_sets_state(mock_classify):
    mock_classify.return_value = IntentResult(
        intent=IntentEnum.TECHNICAL, confidence=0.95, reasoning="clear technical question"
    )
    state = _make_state()
    result = intent_node(state)
    assert result["intent"] == IntentEnum.TECHNICAL
    assert result["intent_confidence"] == pytest.approx(0.95)


@patch("app.graph.nodes.classify_intent")
def test_intent_node_low_confidence_routes_to_escalation(mock_classify):
    mock_classify.return_value = IntentResult(
        intent=IntentEnum.TECHNICAL, confidence=0.2, reasoning="unclear"
    )
    state = _make_state()
    intent_node(state)
    state["intent"] = IntentEnum.TECHNICAL
    state["intent_confidence"] = 0.2
    assert route_from_intent(state) == "escalation_node"


# ─── Escalation node ───────────────────────────────────────────────────────────

def test_escalation_node_creates_ticket():
    state = _make_state(intent=IntentEnum.ESCALATE, intent_confidence=0.1)
    result = escalation_node(state)
    assert result["escalated"] is True
    assert result.get("escalation_result") is not None
    assert result["escalation_result"].ticket_id.startswith("ESC-")


# ─── Routing table coverage ─────────────────────────────────────────────────────

@pytest.mark.parametrize("intent,node", [
    (IntentEnum.TECHNICAL, "product_node"),
    (IntentEnum.GENERAL, "product_node"),
    (IntentEnum.WARRANTY, "warranty_node"),
    (IntentEnum.SPARE_PARTS, "inventory_node"),
    (IntentEnum.INSTALLATION, "scheduling_node"),
    (IntentEnum.ESCALATE, "escalation_node"),
])
def test_all_intents_routed(intent, node):
    state = _make_state(intent=intent, intent_confidence=0.95)
    assert route_from_intent(state) == node
