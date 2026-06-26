"""Escalation agent — creates a human support ticket."""

from __future__ import annotations

import logging

from langchain_core.tools import tool
from langsmith import traceable
from pydantic import BaseModel, Field

from app.schemas.models import EscalationResult
from app.tools.escalation_repo import MockEscalationRepository, EscalationRepository

logger = logging.getLogger(__name__)

_repo: EscalationRepository = MockEscalationRepository()


class EscalationToolInput(BaseModel):
    customer_id: str = Field(description="Unique customer id")
    reason: str = Field(description="Escalation reason")
    priority: str = Field(default="normal", description="Ticket priority")


@tool("create_escalation_ticket_tool", args_schema=EscalationToolInput)
def create_escalation_ticket_tool(customer_id: str, reason: str, priority: str = "normal") -> dict:
    """Create a human-support escalation ticket."""
    result = _repo.create_ticket(customer_id=customer_id, reason=reason, priority=priority)
    return result.model_dump()


@traceable(name="tool.escalation.create_ticket", run_type="tool")
def escalate(
    customer_id: str,
    reason: str,
    priority: str = "normal",
) -> EscalationResult:
    """Create a human escalation ticket."""
    logger.info("Escalating for customer=%s reason=%r priority=%s", customer_id, reason[:60], priority)
    result = create_escalation_ticket_tool.invoke(
        {
            "customer_id": customer_id,
            "reason": reason,
            "priority": priority,
        }
    )
    return EscalationResult.model_validate(result)
