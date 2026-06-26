"""API smoke tests using FastAPI TestClient."""

from __future__ import annotations

from unittest.mock import MagicMock
import pytest
import tempfile
import os
from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient

from app.schemas.models import IntentEnum
from app.memory.conversation_store import ConversationStore


@pytest.fixture
def client():
    """Create a test client with the graph and conv_store mocked out."""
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

    with tempfile.TemporaryDirectory() as tmp:
        conv_store = ConversationStore(db_path=os.path.join(tmp, "test.db"))
        with TestClient(app) as c:
            c.app.state.graph = mock_graph
            c.app.state.conv_store = conv_store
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


@patch("app.api.routes.ingest.get_vector_store")
@patch("app.api.routes.ingest.ingest_file", return_value=7)
def test_ingest_endpoint_happy_path(mock_ingest_file, mock_get_vector_store, client):
    mock_store = MagicMock()
    mock_store._collection.count.return_value = 42
    mock_get_vector_store.return_value = mock_store

    resp = client.post(
        "/api/v1/ingest",
        data={"product_family": "AC", "document_type": "manual"},
        files=[("files", ("ac_manual.pdf", b"fake-pdf-content", "application/pdf"))],
    )

    assert resp.status_code == 200
    data = resp.json()
    assert data["total_files"] == 1
    assert data["total_chunks"] == 7
    assert data["doc_count"] == 42
    assert data["results"][0]["success"] is True
