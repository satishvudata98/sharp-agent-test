"""Warranty repository — interface and mock implementation."""

from __future__ import annotations

import abc
from datetime import date, datetime
from typing import Optional

from app.schemas.models import WarrantyResult


class WarrantyRepository(abc.ABC):
    @abc.abstractmethod
    def check_warranty(
        self,
        customer_id: str,
        product_family: str,
        model_number: Optional[str] = None,
        purchase_date: Optional[str] = None,
    ) -> WarrantyResult:
        ...


class MockWarrantyRepository(WarrantyRepository):
    """In-memory mock. Replace with DB / API adapter in production."""

    # customer_id -> {product_family -> (warranty_end_date_str)}
    _data: dict[str, dict[str, str]] = {
        "C001": {"AC": "2026-12-31", "Refrigerator": "2027-06-30"},
        "C002": {"AC": "2025-01-01"},  # expired
        "C003": {},
    }

    def check_warranty(
        self,
        customer_id: str,
        product_family: str,
        model_number: Optional[str] = None,
        purchase_date: Optional[str] = None,
    ) -> WarrantyResult:
        customer_data = self._data.get(customer_id, {})
        end_date_str = customer_data.get(product_family)

        if end_date_str is None:
            return WarrantyResult(covered=False, reason="No warranty record found for this product.")

        end_date = datetime.strptime(end_date_str, "%Y-%m-%d").date()
        if end_date >= date.today():
            return WarrantyResult(
                covered=True,
                warranty_end_date=end_date_str,
                reason=f"Warranty valid until {end_date_str}.",
            )
        else:
            return WarrantyResult(
                covered=False,
                warranty_end_date=end_date_str,
                reason=f"Warranty expired on {end_date_str}.",
            )
