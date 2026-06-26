"""Inventory repository — interface and mock implementation."""

from __future__ import annotations

import abc
from typing import Optional

from app.schemas.models import InventoryResult


class InventoryRepository(abc.ABC):
    @abc.abstractmethod
    def check_part(self, part_name: str, model_number: Optional[str] = None) -> InventoryResult:
        ...


class MockInventoryRepository(InventoryRepository):
    """In-memory mock. Replace with ERP / warehouse API in production."""

    _stock: dict[str, dict] = {
        "compressor": {
            "in_stock": True,
            "quantity": 5,
            "nearest_warehouse": "Chennai",
            "estimated_delivery_days": 2,
        },
        "remote control": {
            "in_stock": True,
            "quantity": 42,
            "nearest_warehouse": "Mumbai",
            "estimated_delivery_days": 1,
        },
        "filter": {
            "in_stock": True,
            "quantity": 100,
            "nearest_warehouse": "Delhi",
            "estimated_delivery_days": 1,
        },
        "pcb": {
            "in_stock": False,
            "quantity": 0,
            "nearest_warehouse": None,
            "estimated_delivery_days": None,
        },
        "capacitor": {
            "in_stock": True,
            "quantity": 20,
            "nearest_warehouse": "Bangalore",
            "estimated_delivery_days": 3,
        },
    }

    def check_part(self, part_name: str, model_number: Optional[str] = None) -> InventoryResult:
        key = part_name.strip().lower()
        data = self._stock.get(key, {
            "in_stock": False,
            "quantity": 0,
            "nearest_warehouse": None,
            "estimated_delivery_days": None,
        })
        return InventoryResult(
            part_name=part_name,
            in_stock=data["in_stock"],
            quantity=data["quantity"],
            nearest_warehouse=data["nearest_warehouse"],
            estimated_delivery_days=data["estimated_delivery_days"],
        )
