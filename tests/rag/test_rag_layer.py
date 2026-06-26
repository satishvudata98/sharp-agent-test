"""RAG layer unit tests (no LLM calls — tests chunking, filter building, citation formatting)."""

from __future__ import annotations

import pytest
from langchain_core.documents import Document

from app.rag.chunker import chunk_documents
from app.rag.retriever import build_filter, format_citations, format_context_block
from app.schemas.models import RetrievedContext


# ─── Chunker ───────────────────────────────────────────────────────────────────

def test_chunk_preserves_metadata():
    doc = Document(
        page_content="A" * 2000,
        metadata={"source": "test.pdf", "product_family": "AC", "model": "AY-A18PE"},
    )
    chunks = chunk_documents([doc])
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.metadata["source"] == "test.pdf"
        assert chunk.metadata["product_family"] == "AC"


def test_chunk_short_document_stays_single():
    doc = Document(page_content="Short content.", metadata={"source": "test.pdf"})
    chunks = chunk_documents([doc])
    assert len(chunks) == 1


# ─── Filter builder ────────────────────────────────────────────────────────────

def test_filter_none_when_no_args():
    assert build_filter() is None


def test_filter_single_product_family():
    f = build_filter(product_family="AC")
    assert f == {"product_family": {"$eq": "AC"}}


def test_filter_both_fields():
    f = build_filter(product_family="AC", model_number="AY-A18PE")
    assert f is not None
    assert "$and" in f
    clauses = f["$and"]
    assert {"product_family": {"$eq": "AC"}} in clauses
    assert {"model": {"$eq": "AY-A18PE"}} in clauses


# ─── Citation formatting ───────────────────────────────────────────────────────

def test_format_citations():
    contexts = [
        RetrievedContext(content="x", source="manual.pdf", page=5, section="Installation", score=0.9),
        RetrievedContext(content="y", source="warranty.pdf", score=0.8),
    ]
    citations = format_citations(contexts)
    assert len(citations) == 2
    assert "manual.pdf" in citations[0]
    assert "p.5" in citations[0]
    assert "§ Installation" in citations[0]
    assert "warranty.pdf" in citations[1]


def test_format_context_block_empty():
    result = format_context_block([])
    assert "No relevant documentation" in result


def test_format_context_block_with_contexts():
    contexts = [
        RetrievedContext(content="Step 1: Connect power.", source="install.pdf", score=0.95),
    ]
    block = format_context_block(contexts)
    assert "Step 1: Connect power." in block
    assert "install.pdf" in block
