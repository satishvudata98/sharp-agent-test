"""Warranty agent — checks warranty and optionally fetches product context."""

from __future__ import annotations

import logging
from typing import Optional

from app.schemas.models import WarrantyResult
from app.tools.warranty_repo import MockWarrantyRepository, WarrantyRepository

logger = logging.getLogger(__name__)

_repo: WarrantyRepository = MockWarrantyRepository()


def check_warranty(
    customer_id: str,
    product_family: str,
    model_number: Optional[str] = None,
    purchase_date: Optional[str] = None,
) -> WarrantyResult:
    """Check warranty coverage for a customer's product."""
    logger.info("Checking warranty for customer=%s product=%s", customer_id, product_family)
    return _repo.check_warranty(
        customer_id=customer_id,
        product_family=product_family,
        model_number=model_number,
        purchase_date=purchase_date,
    )
