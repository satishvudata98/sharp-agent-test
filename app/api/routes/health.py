"""GET /health endpoint."""

from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()


class HealthResponse(BaseModel):
    status: str
    chroma_collection: str
    doc_count: int


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service health and Chroma collection info."""
    try:
        from app.rag.store import get_vector_store
        store = get_vector_store()
        collection = store._collection
        count = collection.count()
        return HealthResponse(
            status="ok",
            chroma_collection=collection.name,
            doc_count=count,
        )
    except Exception as exc:
        return HealthResponse(status=f"degraded: {exc}", chroma_collection="unknown", doc_count=-1)
