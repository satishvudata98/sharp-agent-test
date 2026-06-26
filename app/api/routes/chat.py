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
    store = request.app.state.conv_store
    config = {"configurable": {"thread_id": body.thread_id}}

    # Ensure the thread exists in the conversation store
    store.ensure_thread(thread_id=body.thread_id, customer_id=body.customer_id)

    # Load prior turns to give the LLM multi-turn context
    prior_turns = store.get_history(body.thread_id)
    messages = [{"role": t["role"], "content": t["content"]} for t in prior_turns]
    messages.append({"role": "user", "content": body.message})

    input_state = {
        "customer_id": body.customer_id,
        "thread_id": body.thread_id,
        "message": body.message,
        "messages": messages,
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

    answer = final_state.get("answer", "")
    next_actions = final_state.get("next_actions", [])
    citations = final_state.get("citations", [])
    escalated = final_state.get("escalated", False)
    escalation = final_state.get("escalation_result")
    escalation_ticket_id = escalation.ticket_id if escalation else None

    # Persist both turns to the conversation store
    store.save_turn(thread_id=body.thread_id, role="user", content=body.message)
    store.save_turn(
        thread_id=body.thread_id,
        role="assistant",
        content=answer,
        next_actions=next_actions,
        citations=citations,
        escalated=escalated,
        escalation_ticket_id=escalation_ticket_id,
    )

    # Auto-title thread from first message (only updates while title is 'New Chat')
    store.set_title(thread_id=body.thread_id, title=body.message[:80])

    return SupportResponse(
        thread_id=body.thread_id,
        answer=answer,
        next_actions=next_actions,
        citations=citations,
        intent=final_state.get("intent"),
        escalated=escalated,
        escalation_ticket_id=escalation_ticket_id,
    )
