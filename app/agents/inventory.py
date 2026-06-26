"""Inventory agent — checks spare part availability."""

from __future__ import annotations

import logging
from typing import Optional

from app.schemas.models import InventoryResult
from app.tools.inventory_repo import MockInventoryRepository, InventoryRepository

logger = logging.getLogger(__name__)

_repo: InventoryRepository = MockInventoryRepository()


def check_inventory(
    part_name: str,
    model_number: Optional[str] = None,
) -> InventoryResult:
    """Check spare part availability in the warehouse network."""
    logger.info("Checking inventory for part=%r model=%s", part_name, model_number)
    return _repo.check_part(part_name=part_name, model_number=model_number)
