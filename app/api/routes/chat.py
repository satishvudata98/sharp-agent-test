"""POST /chat endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Request, HTTPException

from app.schemas.models import (
    IntentEnum,
    SupportRequest,
    SupportResponse,
)

router = APIRouter()


@router.post("/chat", response_model=SupportResponse)
async def chat(request: Request, body: SupportRequest) -> SupportResponse:
    """Run the support graph for a customer message."""
    graph = request.app.state.graph
    config = {"configurable": {"thread_id": body.thread_id}}

    input_state = {
        "customer_id": body.customer_id,
        "thread_id": body.thread_id,
        "message": body.message,
        "product_family": body.product_family,
        "model_number": body.model_number,
        "retrieved_contexts": [],
        "errors": [],
        "escalated": False,
        "next_actions": [],
        "citations": [],
    }

    try:
        final_state = await graph.ainvoke(input_state, config=config)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Graph execution failed: {exc}") from exc

    escalation = final_state.get("escalation_result")
    return SupportResponse(
        thread_id=body.thread_id,
        answer=final_state.get("answer", ""),
        next_actions=final_state.get("next_actions", []),
        citations=final_state.get("citations", []),
        intent=final_state.get("intent"),
        escalated=final_state.get("escalated", False),
        escalation_ticket_id=escalation.ticket_id if escalation else None,
    )
