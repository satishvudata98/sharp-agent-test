"""Escalation repository — interface and mock implementation."""

from __future__ import annotations

import abc
import uuid

from app.schemas.models import EscalationResult


class EscalationRepository(abc.ABC):
    @abc.abstractmethod
    def create_ticket(
        self,
        customer_id: str,
        reason: str,
        priority: str = "normal",
    ) -> EscalationResult:
        ...


class MockEscalationRepository(EscalationRepository):
    """In-memory mock. Replace with CRM/ticketing system in production."""

    _tickets: list[dict] = []

    def create_ticket(
        self,
        customer_id: str,
        reason: str,
        priority: str = "normal",
    ) -> EscalationResult:
        ticket_id = f"ESC-{uuid.uuid4().hex[:8].upper()}"
        self._tickets.append({
            "ticket_id": ticket_id,
            "customer_id": customer_id,
            "reason": reason,
            "priority": priority,
        })
        return EscalationResult(
            ticket_id=ticket_id,
            reason=reason,
            priority=priority,
        )
