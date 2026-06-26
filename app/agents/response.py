"""Response synthesis agent — composes the final customer-facing answer."""

from __future__ import annotations

import logging
from typing import Optional

from langchain_openai import AzureChatOpenAI
from langsmith import traceable

from app.config.settings import get_settings
from app.schemas.models import (
    EscalationResult,
    InventoryResult,
    RetrievedContext,
    SchedulingResult,
    WarrantyResult,
)
from app.rag.retriever import format_citations

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a Sharp India customer support agent composing a final response.
Write a clear, polite, and helpful reply to the customer.
Use only the information provided — do not invent facts.
End with 1-3 concrete next actions the customer should take.
"""


def _get_llm() -> AzureChatOpenAI:
    s = get_settings()
    return AzureChatOpenAI(
        azure_endpoint=s.azure_openai_endpoint,
        api_key=s.azure_openai_api_key,
        api_version=s.openai_api_version,
        azure_deployment=s.azure_deployment_chat,
        temperature=0.2,
        max_tokens=1024,
    )


def _build_context_summary(
    product_answer: Optional[str],
    retrieved_contexts: list[RetrievedContext],
    warranty: Optional[WarrantyResult],
    inventory: Optional[InventoryResult],
    scheduling: Optional[SchedulingResult],
    escalation: Optional[EscalationResult],
) -> str:
    parts: list[str] = []
    if product_answer:
        parts.append(f"[Product Knowledge]\n{product_answer}")
    if warranty:
        parts.append(
            f"[Warranty Status]\nCovered: {warranty.covered} — {warranty.reason}"
        )
    if inventory:
        stock = "In stock" if inventory.in_stock else "Out of stock"
        delivery = (
            f", delivery in {inventory.estimated_delivery_days} day(s) from {inventory.nearest_warehouse}"
            if inventory.in_stock else ""
        )
        parts.append(f"[Spare Parts]\n{inventory.part_name}: {stock}{delivery}")
    if scheduling:
        if scheduling.booked:
            parts.append(
                f"[Appointment]\nBooked: {scheduling.slot} with {scheduling.technician_name} "
                f"(Ticket: {scheduling.ticket_id})"
            )
        else:
            parts.append(f"[Appointment]\n{scheduling.reason}")
    if escalation:
        parts.append(f"[Escalation]\nTicket {escalation.ticket_id} created ({escalation.priority} priority)")
    return "\n\n".join(parts) if parts else "No additional context available."


@traceable(name="agent.response.compose", run_type="chain")
def compose_response(
    customer_message: str,
    product_answer: Optional[str] = None,
    retrieved_contexts: Optional[list[RetrievedContext]] = None,
    warranty: Optional[WarrantyResult] = None,
    inventory: Optional[InventoryResult] = None,
    scheduling: Optional[SchedulingResult] = None,
    escalation: Optional[EscalationResult] = None,
) -> tuple[str, list[str]]:
    """Compose the final response. Returns (answer_text, next_actions_list)."""
    contexts = retrieved_contexts or []
    summary = _build_context_summary(
        product_answer, contexts, warranty, inventory, scheduling, escalation
    )
    citations = format_citations(contexts)

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Customer message: {customer_message}\n\n"
                f"Available information:\n{summary}\n\n"
                "Please write a final customer response followed by next actions."
            ),
        },
    ]

    try:
        response = _get_llm().invoke(messages)
        full_text = response.content if hasattr(response, "content") else str(response)
    except Exception as exc:
        logger.error("Response synthesis failed: %s", exc)
        full_text = (
            "We're sorry, there was a technical issue processing your request. "
            "A support agent will reach out to you shortly."
        )

    # Simple extraction: split on "Next actions" or "Next steps" section if present
    lower = full_text.lower()
    if "next action" in lower or "next step" in lower:
        split_idx = max(lower.find("next action"), lower.find("next step"))
        answer = full_text[:split_idx].strip()
        next_block = full_text[split_idx:].strip()
        next_actions = [
            line.lstrip("•-*123456789. ").strip()
            for line in next_block.splitlines()
            if line.strip() and not line.lower().startswith("next")
        ]
    else:
        answer = full_text
        next_actions = []

    return answer, next_actions
