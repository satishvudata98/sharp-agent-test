"""Scheduling agent — books technician appointments."""

from __future__ import annotations

import logging
from typing import Optional

from app.schemas.models import SchedulingResult
from app.tools.scheduling_repo import MockSchedulingRepository, SchedulingRepository

logger = logging.getLogger(__name__)

_repo: SchedulingRepository = MockSchedulingRepository()


def book_appointment(
    customer_id: str,
    product_family: str,
    preferred_date: Optional[str] = None,
) -> SchedulingResult:
    """Book a technician appointment for the customer."""
    logger.info(
        "Booking appointment for customer=%s product=%s preferred_date=%s",
        customer_id, product_family, preferred_date,
    )
    return _repo.book_appointment(
        customer_id=customer_id,
        product_family=product_family,
        preferred_date=preferred_date,
    )
