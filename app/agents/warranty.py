"""Warranty agent — checks warranty and optionally fetches product context."""

from __future__ import annotations

import logging
from typing import Optional

from langchain_core.tools import tool
from langsmith import traceable
from pydantic import BaseModel, Field

from app.schemas.models import WarrantyResult
from app.tools.warranty_repo import MockWarrantyRepository, WarrantyRepository

logger = logging.getLogger(__name__)

_repo: WarrantyRepository = MockWarrantyRepository()


class WarrantyToolInput(BaseModel):
    customer_id: str = Field(description="Unique customer id")
    product_family: str = Field(description="Product line, e.g. AC")
    model_number: Optional[str] = Field(default=None, description="Model number")
    purchase_date: Optional[str] = Field(default=None, description="Purchase date if provided")


@tool("check_warranty_tool", args_schema=WarrantyToolInput)
def check_warranty_tool(
    customer_id: str,
    product_family: str,
    model_number: Optional[str] = None,
    purchase_date: Optional[str] = None,
) -> dict:
    """Check Sharp warranty eligibility and coverage details."""
    result = _repo.check_warranty(
        customer_id=customer_id,
        product_family=product_family,
        model_number=model_number,
        purchase_date=purchase_date,
    )
    return result.model_dump()


@traceable(name="tool.warranty.check", run_type="tool")
def check_warranty(
    customer_id: str,
    product_family: str,
    model_number: Optional[str] = None,
    purchase_date: Optional[str] = None,
) -> WarrantyResult:
    """Check warranty coverage for a customer's product."""
    logger.info("Checking warranty for customer=%s product=%s", customer_id, product_family)
    result = check_warranty_tool.invoke(
        {
            "customer_id": customer_id,
            "product_family": product_family,
            "model_number": model_number,
            "purchase_date": purchase_date,
        }
    )
    return WarrantyResult.model_validate(result)
