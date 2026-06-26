"""API smoke tests using FastAPI TestClient."""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient

from app.schemas.models import IntentEnum


@pytest.fixture
def client():
    """Create a test client with the graph mocked out."""
    from app.api.main import create_app

    app = create_app()
    # Inject a mock graph into app state
    mock_state = {
        "answer": "Your AC filter should be cleaned monthly.",
        "next_actions": ["Clean the filter", "Check refrigerant levels"],
        "citations": ["[1] AC-Manual.pdf, p.12"],
        "intent": IntentEnum.TECHNICAL,
        "escalated": False,
        "escalation_result": None,
    }
    mock_graph = AsyncMock()
    mock_graph.ainvoke = AsyncMock(return_value=mock_state)

    with TestClient(app) as c:
        c.app.state.graph = mock_graph
        yield c


def test_health_endpoint(client):
    # /health may degrade if Chroma not set up in test env — just ensure it returns 200
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert "status" in data


def test_chat_endpoint_happy_path(client):
    payload = {
        "customer_id": "C001",
        "thread_id": "T-test-001",
        "message": "How often should I clean my AC filter?",
        "product_family": "AC",
    }
    resp = client.post("/api/v1/chat", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["thread_id"] == "T-test-001"
    assert len(data["answer"]) > 0
    assert data["escalated"] is False


def test_chat_endpoint_missing_required_field(client):
    resp = client.post("/api/v1/chat", json={"message": "hello"})  # missing customer_id & thread_id
    assert resp.status_code == 422
