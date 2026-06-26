"""Unit tests for intent routing, warranty eligibility, inventory, scheduling, and escalation."""

from __future__ import annotations

import pytest
from datetime import date, timedelta

from app.schemas.models import IntentEnum, SupportGraphState
from app.graph.router import route_from_intent
from app.tools.warranty_repo import MockWarrantyRepository
from app.tools.inventory_repo import MockInventoryRepository
from app.tools.scheduling_repo import MockSchedulingRepository
from app.tools.escalation_repo import MockEscalationRepository


# ─── Intent routing ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("intent,expected_node", [
    (IntentEnum.TECHNICAL, "product_node"),
    (IntentEnum.GENERAL, "product_node"),
    (IntentEnum.WARRANTY, "warranty_node"),
    (IntentEnum.SPARE_PARTS, "inventory_node"),
    (IntentEnum.INSTALLATION, "scheduling_node"),
    (IntentEnum.ESCALATE, "escalation_node"),
])
def test_route_from_intent(intent, expected_node):
    state: SupportGraphState = {
        "intent": intent,
        "intent_confidence": 0.95,
        "customer_id": "C001",
        "thread_id": "T001",
        "message": "test",
    }
    assert route_from_intent(state) == expected_node


def test_route_low_confidence_goes_to_escalation():
    state: SupportGraphState = {
        "intent": IntentEnum.TECHNICAL,
        "intent_confidence": 0.3,  # below 0.6 threshold
        "customer_id": "C001",
        "thread_id": "T001",
        "message": "test",
    }
    assert route_from_intent(state) == "escalation_node"


# ─── Warranty ──────────────────────────────────────────────────────────────────

def test_warranty_covered():
    repo = MockWarrantyRepository()
    result = repo.check_warranty("C001", "AC")
    assert result.covered is True
    assert result.warranty_end_date is not None


def test_warranty_expired():
    repo = MockWarrantyRepository()
    result = repo.check_warranty("C002", "AC")
    assert result.covered is False
    assert "expired" in result.reason.lower()


def test_warranty_no_record():
    repo = MockWarrantyRepository()
    result = repo.check_warranty("C999", "AC")
    assert result.covered is False
    assert "no warranty record" in result.reason.lower()


# ─── Inventory ─────────────────────────────────────────────────────────────────

def test_inventory_in_stock():
    repo = MockInventoryRepository()
    result = repo.check_part("compressor")
    assert result.in_stock is True
    assert result.quantity > 0
    assert result.nearest_warehouse is not None


def test_inventory_out_of_stock():
    repo = MockInventoryRepository()
    result = repo.check_part("pcb")
    assert result.in_stock is False
    assert result.quantity == 0


def test_inventory_unknown_part():
    repo = MockInventoryRepository()
    result = repo.check_part("flux capacitor")
    assert result.in_stock is False  # defaults to out of stock


# ─── Scheduling ────────────────────────────────────────────────────────────────

def test_scheduling_books_slot():
    repo = MockSchedulingRepository()
    result = repo.book_appointment("C001", "AC")
    assert result.booked is True
    assert result.ticket_id is not None
    assert result.technician_name is not None


def test_scheduling_conflict_when_all_booked():
    repo = MockSchedulingRepository()
    # Book all available slots
    for _ in range(len(repo._available_slots) + 1):
        repo.book_appointment("C001", "AC")
    result = repo.book_appointment("C001", "AC")
    assert result.booked is False


# ─── Escalation ────────────────────────────────────────────────────────────────

def test_escalation_creates_ticket():
    repo = MockEscalationRepository()
    result = repo.create_ticket("C001", "Repeated failure", priority="high")
    assert result.ticket_id.startswith("ESC-")
    assert result.priority == "high"
    assert len(repo._tickets) > 0
