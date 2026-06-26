"""LangGraph node functions — each node updates the shared state."""

from __future__ import annotations

import logging
from langsmith import traceable

from app.agents.intent import classify_intent
from app.agents.product import answer_from_docs
from app.agents.warranty import check_warranty
from app.agents.inventory import check_inventory
from app.agents.scheduling import book_appointment
from app.agents.escalation import escalate
from app.agents.response import compose_response
from app.schemas.models import IntentEnum, SupportGraphState

logger = logging.getLogger(__name__)


@traceable(name="node.intent", run_type="chain")
def intent_node(state: SupportGraphState) -> dict:
    result = classify_intent(
        message=state["message"],
        product_family=state.get("product_family"),
    )
    return {
        "intent": result.intent,
        "intent_confidence": result.confidence,
    }


@traceable(name="node.product", run_type="chain")
def product_node(state: SupportGraphState) -> dict:
    try:
        answer, contexts = answer_from_docs(
            question=state["message"],
            product_family=state.get("product_family"),
            model_number=state.get("model_number"),
        )
        return {"retrieved_contexts": contexts, "product_answer": answer}
    except Exception as exc:
        logger.error("product_node error: %s", exc)
        return {"errors": (state.get("errors") or []) + [str(exc)]}


@traceable(name="node.warranty", run_type="chain")
def warranty_node(state: SupportGraphState) -> dict:
    try:
        # Also fetch product context in parallel-friendly way
        answer, contexts = answer_from_docs(
            question=state["message"],
            product_family=state.get("product_family"),
            model_number=state.get("model_number"),
        )
        result = check_warranty(
            customer_id=state["customer_id"],
            product_family=state.get("product_family", ""),
            model_number=state.get("model_number"),
        )
        return {
            "warranty_result": result,
            "retrieved_contexts": contexts,
            "product_answer": answer,
        }
    except Exception as exc:
        logger.error("warranty_node error: %s", exc)
        return {"errors": (state.get("errors") or []) + [str(exc)]}


@traceable(name="node.inventory", run_type="chain")
def inventory_node(state: SupportGraphState) -> dict:
    try:
        # Extract part name heuristically from the message
        msg = state["message"].lower()
        # Simplified: look for common spare-part keywords
        part_keywords = ["compressor", "remote control", "filter", "pcb", "capacitor", "remote"]
        part_name = next((kw for kw in part_keywords if kw in msg), "spare part")

        answer, contexts = answer_from_docs(
            question=state["message"],
            product_family=state.get("product_family"),
            model_number=state.get("model_number"),
        )
        result = check_inventory(
            part_name=part_name,
            model_number=state.get("model_number"),
        )
        return {
            "inventory_result": result,
            "retrieved_contexts": contexts,
            "product_answer": answer,
        }
    except Exception as exc:
        logger.error("inventory_node error: %s", exc)
        return {"errors": (state.get("errors") or []) + [str(exc)]}


@traceable(name="node.scheduling", run_type="chain")
def scheduling_node(state: SupportGraphState) -> dict:
    try:
        result = book_appointment(
            customer_id=state["customer_id"],
            product_family=state.get("product_family", "General"),
        )
        return {"scheduling_result": result}
    except Exception as exc:
        logger.error("scheduling_node error: %s", exc)
        return {"errors": (state.get("errors") or []) + [str(exc)]}


@traceable(name="node.escalation", run_type="chain")
def escalation_node(state: SupportGraphState) -> dict:
    confidence = state.get("intent_confidence", 1.0)
    intent = state.get("intent")
    reason = (
        f"Low confidence intent classification ({confidence:.0%})"
        if confidence < 0.6
        else f"Explicit escalation requested (intent={intent})"
    )
    try:
        result = escalate(
            customer_id=state["customer_id"],
            reason=reason,
        )
        return {"escalation_result": result, "escalated": True}
    except Exception as exc:
        logger.error("escalation_node error: %s", exc)
        return {"errors": (state.get("errors") or []) + [str(exc)], "escalated": True}


@traceable(name="node.response", run_type="chain")
def response_node(state: SupportGraphState) -> dict:
    try:
        answer, next_actions = compose_response(
            customer_message=state["message"],
            product_answer=state.get("product_answer"),  # type: ignore[arg-type]
            retrieved_contexts=state.get("retrieved_contexts", []),
            warranty=state.get("warranty_result"),
            inventory=state.get("inventory_result"),
            scheduling=state.get("scheduling_result"),
            escalation=state.get("escalation_result"),
        )
        from app.rag.retriever import format_citations
        citations = format_citations(state.get("retrieved_contexts", []))
        return {
            "answer": answer,
            "next_actions": next_actions,
            "citations": citations,
        }
    except Exception as exc:
        logger.error("response_node error: %s", exc)
        return {
            "answer": "We encountered an issue generating your response. A support agent will follow up shortly.",
            "next_actions": ["Contact Sharp India support at 1800-XXX-XXXX"],
            "citations": [],
        }
