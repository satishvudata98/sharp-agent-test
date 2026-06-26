"""RAG retriever with metadata pre-filtering and citation formatting."""

from __future__ import annotations

import logging
from typing import Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.schemas.models import RetrievedContext

logger = logging.getLogger(__name__)

_TOP_K = 5


def build_filter(
    product_family: Optional[str] = None,
    model_number: Optional[str] = None,
) -> Optional[dict]:
    """Build a Chroma $and/$eq metadata filter when fields are provided."""
    clauses: list[dict] = []
    if product_family:
        clauses.append({"product_family": {"$eq": product_family}})
    if model_number:
        clauses.append({"model": {"$eq": model_number}})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def retrieve(
    query: str,
    store: Chroma,
    product_family: Optional[str] = None,
    model_number: Optional[str] = None,
    k: int = _TOP_K,
) -> list[RetrievedContext]:
    """Retrieve top-k chunks with optional metadata pre-filtering."""
    where = build_filter(product_family, model_number)
    try:
        results: list[tuple[Document, float]] = store.similarity_search_with_score(
            query, k=k, filter=where
        )
    except Exception:
        logger.warning("Filtered search failed; retrying without filter", exc_info=True)
        results = store.similarity_search_with_score(query, k=k)

    contexts: list[RetrievedContext] = []
    for doc, score in results:
        m = doc.metadata
        contexts.append(
            RetrievedContext(
                content=doc.page_content,
                source=m.get("source", "unknown"),
                page=m.get("page"),
                section=m.get("section"),
                score=float(score),
            )
        )
    logger.debug("Retrieved %d contexts for query=%r", len(contexts), query[:60])
    return contexts


def format_citations(contexts: list[RetrievedContext]) -> list[str]:
    """Return human-readable citation strings."""
    citations: list[str] = []
    for i, ctx in enumerate(contexts, 1):
        page_info = f", p.{ctx.page}" if ctx.page is not None else ""
        section_info = f" § {ctx.section}" if ctx.section else ""
        citations.append(f"[{i}] {ctx.source}{page_info}{section_info}")
    return citations


def format_context_block(contexts: list[RetrievedContext]) -> str:
    """Return a formatted block of retrieved text for LLM prompt injection."""
    if not contexts:
        return "No relevant documentation found."
    parts: list[str] = []
    for i, ctx in enumerate(contexts, 1):
        parts.append(f"[Source {i}: {ctx.source}]\n{ctx.content}")
    return "\n\n---\n\n".join(parts)
