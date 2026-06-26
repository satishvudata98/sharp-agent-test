"""Escalation agent — creates a human support ticket."""

from __future__ import annotations

import logging

from app.schemas.models import EscalationResult
from app.tools.escalation_repo import MockEscalationRepository, EscalationRepository

logger = logging.getLogger(__name__)

_repo: EscalationRepository = MockEscalationRepository()


def escalate(
    customer_id: str,
    reason: str,
    priority: str = "normal",
) -> EscalationResult:
    """Create a human escalation ticket."""
    logger.info("Escalating for customer=%s reason=%r priority=%s", customer_id, reason[:60], priority)
    return _repo.create_ticket(customer_id=customer_id, reason=reason, priority=priority)
