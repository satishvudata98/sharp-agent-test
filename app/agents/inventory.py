"""Inventory agent — checks spare part availability."""

from __future__ import annotations

import logging
from typing import Optional

from langchain_core.tools import tool
from langsmith import traceable
from pydantic import BaseModel, Field

from app.schemas.models import InventoryResult
from app.tools.inventory_repo import MockInventoryRepository, InventoryRepository

logger = logging.getLogger(__name__)

_repo: InventoryRepository = MockInventoryRepository()


class InventoryToolInput(BaseModel):
    part_name: str = Field(description="Spare part to check")
    model_number: Optional[str] = Field(default=None, description="Product model number")


@tool("check_inventory_tool", args_schema=InventoryToolInput)
def check_inventory_tool(part_name: str, model_number: Optional[str] = None) -> dict:
    """Check spare part inventory and warehouse availability."""
    result = _repo.check_part(part_name=part_name, model_number=model_number)
    return result.model_dump()


@traceable(name="tool.inventory.check", run_type="tool")
def check_inventory(
    part_name: str,
    model_number: Optional[str] = None,
) -> InventoryResult:
    """Check spare part availability in the warehouse network."""
    logger.info("Checking inventory for part=%r model=%s", part_name, model_number)
    result = check_inventory_tool.invoke(
        {"part_name": part_name, "model_number": model_number}
    )
    return InventoryResult.model_validate(result)
