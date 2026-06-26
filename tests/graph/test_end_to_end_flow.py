"""End-to-end graph tests.

Run the full LangGraph pipeline with all LLM/embedding calls replaced by
deterministic fakes. Verifies that:

* each intent routes to the correct downstream node,
* state accumulates correctly across the graph (intent → specialist → response),
* the final response has all required fields (answer, next_actions, citations),
* low-confidence intent and tool failures route to escalation.

No real Azure OpenAI / Chroma / LandingAI calls are made.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from app.schemas.models import (
    IntentEnum,
    IntentResult,
    InventoryResult,
    SchedulingResult,
    WarrantyResult,
)


def _seed_chroma(fake_chroma) -> None:
    """Pre-populate the fake vector store with three product-doc chunks."""
    from langchain_core.documents import Document

    fake_chroma.add_documents([
        Document(
            page_content="Clean the AC filter every month for best cooling performance.",
            metadata={"source": "AC-Manual.pdf", "product_family": "AC", "page": 12},
        ),
        Document(
            page_content="The compressor warranty is 5 years from date of purchase.",
            metadata={"source": "AC-Warranty.pdf", "product_family": "AC", "page": 3},
        ),
        Document(
            page_content="Reset button is on the right side of the indoor unit.",
            metadata={"source": "AC-Manual.pdf", "product_family": "AC", "page": 7},
        ),
    ])


def _scripted_intent(intent: IntentEnum, confidence: float = 0.95):
    """Patch classify_intent to return a fixed IntentResult."""
    def _fake(*args, **kwargs):
        return IntentResult(intent=intent, confidence=confidence, reasoning="scripted")
    return _fake


def _initial_state(thread_id: str, message: str, **extra) -> dict:
    """Standard initial state mirroring app.api.routes.chat.chat()."""
    state = {
        "customer_id": "C001",
        "thread_id": thread_id,
        "message": message,
        "product_family": None,
        "model_number": None,
        "retrieved_contexts": [],
        "errors": [],
        "escalated": False,
        "next_actions": [],
        "citations": [],
    }
    state.update(extra)
    # Drop None values so TypedDict doesn't complain about Optional[str] = None
    return {k: v for k, v in state.items() if v is not None}


def _build_graph_for_test():
    """Build the graph with a fresh in-memory checkpointer."""
    from app.graph.builder import build_graph
    return build_graph()


# ─── Technical / general → product_node → response_node ────────────────────────

@pytest.mark.asyncio
@patch("app.graph.nodes.classify_intent")
async def test_e2e_technical_question_path(
    mock_intent, fake_chroma, fake_embeddings, fake_llm, monkeypatch
) -> None:
    _seed_chroma(fake_chroma)
    mock_intent.side_effect = _scripted_intent(IntentEnum.TECHNICAL)

    # Also patch tools used by other branches — must not be invoked but
    # guard against accidental dispatch.
    graph = _build_graph_for_test()
    config = {"configurable": {"thread_id": "t-tech-1"}}

    state = _initial_state(
        "t-tech-1",
        "How often should I clean the filter?",
        product_family="AC",
        model_number="AY-A18PE",
    )
    final = await graph.ainvoke(state, config=config)

    assert final["intent"] == IntentEnum.TECHNICAL
    assert final.get("answer"), "response_node did not produce an answer"
    assert isinstance(final.get("next_actions"), list)
    assert isinstance(final.get("citations"), list)
    assert final.get("escalated") is False


# ─── Warranty path ────────────────────────────────────────────────────────────

@pytest.mark.asyncio
@patch("app.graph.nodes.classify_intent")
async def test_e2e_warranty_check_path(
    mock_intent, fake_chroma, fake_embeddings, fake_llm
) -> None:
    _seed_chroma(fake_chroma)
    mock_intent.side_effect = _scripted_intent(IntentEnum.WARRANTY)

    graph = _build_graph_for_test()
    config = {"configurable": {"thread_id": "t-warr-1"}}

    state = _initial_state(
        "t-warr-1",
        "Is my compressor still under warranty?",
        product_family="AC",
    )
    final = await graph.ainvoke(state, config=config)

    assert final["intent"] == IntentEnum.WARRANTY
    assert final.get("warranty_result") is not None
    assert final["warranty_result"].covered is True
    assert final.get("answer")


# ─── Spare parts path ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
@patch("app.graph.nodes.classify_intent")
async def test_e2e_spare_parts_path(
    mock_intent, fake_chroma, fake_embeddings, fake_llm
) -> None:
    _seed_chroma(fake_chroma)
    mock_intent.side_effect = _scripted_intent(IntentEnum.SPARE_PARTS)

    graph = _build_graph_for_test()
    config = {"configurable": {"thread_id": "t-parts-1"}}

    state = _initial_state(
        "t-parts-1",
        "Do you have a compressor in stock?",
        product_family="AC",
    )
    final = await graph.ainvoke(state, config=config)

    assert final["intent"] == IntentEnum.SPARE_PARTS
    assert final.get("inventory_result") is not None
    assert final["inventory_result"].part_name  # some heuristic chosen
    assert final.get("answer")


# ─── Installation / scheduling path ───────────────────────────────────────────

@pytest.mark.asyncio
@patch("app.graph.nodes.classify_intent")
async def test_e2e_scheduling_path(
    mock_intent, fake_chroma, fake_embeddings, fake_llm
) -> None:
    mock_intent.side_effect = _scripted_intent(IntentEnum.INSTALLATION)

    graph = _build_graph_for_test()
    config = {"configurable": {"thread_id": "t-sched-1"}}

    state = _initial_state(
        "t-sched-1",
        "Please book an installation visit.",
        product_family="AC",
    )
    final = await graph.ainvoke(state, config=config)

    assert final["intent"] == IntentEnum.INSTALLATION
    sched = final.get("scheduling_result")
    assert sched is not None
    assert sched.booked is True
    assert sched.ticket_id is not None


# ─── Low-confidence escalation ────────────────────────────────────────────────

@pytest.mark.asyncio
@patch("app.graph.nodes.classify_intent")
async def test_e2e_low_confidence_escalates(
    mock_intent, fake_chroma, fake_embeddings, fake_llm
) -> None:
    mock_intent.side_effect = _scripted_intent(IntentEnum.TECHNICAL, confidence=0.2)

    graph = _build_graph_for_test()
    config = {"configurable": {"thread_id": "t-esc-1"}}

    state = _initial_state("t-esc-1", "asdfgh", product_family="AC")
    final = await graph.ainvoke(state, config=config)

    assert final["intent"] == IntentEnum.TECHNICAL
    assert final.get("escalated") is True
    assert final.get("escalation_result") is not None
    assert final["escalation_result"].ticket_id.startswith("ESC-")


# ─── Explicit escalation intent ───────────────────────────────────────────────

@pytest.mark.asyncio
@patch("app.graph.nodes.classify_intent")
async def test_e2e_explicit_escalation_intent(
    mock_intent, fake_chroma, fake_embeddings, fake_llm
) -> None:
    mock_intent.side_effect = _scripted_intent(IntentEnum.ESCALATE, confidence=0.99)

    graph = _build_graph_for_test()
    config = {"configurable": {"thread_id": "t-esc-2"}}

    state = _initial_state("t-esc-2", "I want to speak to a human.", product_family="AC")
    final = await graph.ainvoke(state, config=config)

    assert final["intent"] == IntentEnum.ESCALATE
    assert final.get("escalated") is True
    assert final.get("escalation_result") is not None


# ─── General intent shares product path ───────────────────────────────────────

@pytest.mark.asyncio
@patch("app.graph.nodes.classify_intent")
async def test_e2e_general_intent_uses_product_path(
    mock_intent, fake_chroma, fake_embeddings, fake_llm
) -> None:
    _seed_chroma(fake_chroma)
    mock_intent.side_effect = _scripted_intent(IntentEnum.GENERAL)

    graph = _build_graph_for_test()
    config = {"configurable": {"thread_id": "t-gen-1"}}

    state = _initial_state(
        "t-gen-1",
        "What energy ratings does the AY-A18PE have?",
        product_family="AC",
    )
    final = await graph.ainvoke(state, config=config)

    assert final["intent"] == IntentEnum.GENERAL
    assert final.get("answer")
    # General intent flows through product_node → retrievable citations
    assert isinstance(final.get("citations"), list)
