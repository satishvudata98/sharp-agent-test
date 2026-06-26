"""Scheduling repository — interface and mock implementation."""

from __future__ import annotations

import abc
import uuid
from typing import Optional

from app.schemas.models import SchedulingResult


class SchedulingRepository(abc.ABC):
    @abc.abstractmethod
    def book_appointment(
        self,
        customer_id: str,
        product_family: str,
        preferred_date: Optional[str] = None,
    ) -> SchedulingResult:
        ...


class MockSchedulingRepository(SchedulingRepository):
    """In-memory mock. Replace with scheduling service in production."""

    # Simulated slot availability: True = available
    _available_slots: list[tuple[str, str]] = [
        ("2026-06-28 10:00", "Rajan Kumar"),
        ("2026-06-28 14:00", "Priya Sharma"),
        ("2026-06-29 09:00", "Suresh Patel"),
        ("2026-06-29 16:00", "Anita Singh"),
    ]
    _booked: set[str] = set()

    def book_appointment(
        self,
        customer_id: str,
        product_family: str,
        preferred_date: Optional[str] = None,
    ) -> SchedulingResult:
        for slot, technician in self._available_slots:
            if slot not in self._booked:
                if preferred_date is None or slot.startswith(preferred_date):
                    self._booked.add(slot)
                    ticket_id = f"SCHED-{uuid.uuid4().hex[:8].upper()}"
                    return SchedulingResult(
                        booked=True,
                        slot=slot,
                        technician_name=technician,
                        ticket_id=ticket_id,
                        reason=f"Appointment confirmed for {product_family} service.",
                    )

        return SchedulingResult(
            booked=False,
            reason="No available slots match your preferred date. Please contact support for manual scheduling.",
        )
