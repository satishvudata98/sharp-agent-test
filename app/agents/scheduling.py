"""Scheduling agent — books technician appointments."""

from __future__ import annotations

import logging
from typing import Optional

from langchain_core.tools import tool
from langsmith import traceable
from pydantic import BaseModel, Field

from app.schemas.models import SchedulingResult
from app.tools.scheduling_repo import MockSchedulingRepository, SchedulingRepository

logger = logging.getLogger(__name__)

_repo: SchedulingRepository = MockSchedulingRepository()


class SchedulingToolInput(BaseModel):
    customer_id: str = Field(description="Unique customer id")
    product_family: str = Field(description="Product line")
    preferred_date: Optional[str] = Field(default=None, description="Preferred service date")


@tool("book_appointment_tool", args_schema=SchedulingToolInput)
def book_appointment_tool(
    customer_id: str,
    product_family: str,
    preferred_date: Optional[str] = None,
) -> dict:
    """Book a technician visit and return slot and ticket details."""
    result = _repo.book_appointment(
        customer_id=customer_id,
        product_family=product_family,
        preferred_date=preferred_date,
    )
    return result.model_dump()


@traceable(name="tool.scheduling.book", run_type="tool")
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
    result = book_appointment_tool.invoke(
        {
            "customer_id": customer_id,
            "product_family": product_family,
            "preferred_date": preferred_date,
        }
    )
    return SchedulingResult.model_validate(result)
