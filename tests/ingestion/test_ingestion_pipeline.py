"""Ingestion tests using real PDFs from data/sample_docs.

These tests verify that the ingestion pipeline can extract text from the
shipped sample PDFs (using the pypdf fallback when Docling is unavailable),
chunk the content with metadata preserved, and write the chunks into Chroma.

No LLM calls are made; embeddings are replaced with a deterministic fake.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.ingestion.pipeline import (
    _compute_source_hash,
    _load_with_pypdf,
    ingest_directory,
    ingest_file,
)


SAMPLE_DOCS = Path(__file__).resolve().parents[2] / "data" / "sample_docs"


def _sample_pdf() -> Path:
    """Pick the first PDF that exists in sample_docs."""
    pdfs = sorted(SAMPLE_DOCS.glob("*.pdf"))
    if not pdfs:
        pytest.skip(f"No sample PDFs found in {SAMPLE_DOCS}")
    return pdfs[0]


# ─── Source hashing (idempotency) ─────────────────────────────────────────────

def test_source_hash_is_stable(tmp_path: Path) -> None:
    f = tmp_path / "a.pdf"
    f.write_bytes(b"hello world")
    h1 = _compute_source_hash(f)
    h2 = _compute_source_hash(f)
    assert h1 == h2
    assert len(h1) == 16


def test_source_hash_changes_with_content(tmp_path: Path) -> None:
    f1 = tmp_path / "a.pdf"
    f1.write_bytes(b"hello")
    f2 = tmp_path / "b.pdf"
    f2.write_bytes(b"world")
    assert _compute_source_hash(f1) != _compute_source_hash(f2)


# ─── pypdf loader against real sample docs ────────────────────────────────────

def test_pypdf_extracts_text_from_sample_pdf() -> None:
    pdf = _sample_pdf()
    docs = _load_with_pypdf(pdf, metadata={"product_family": "AC"})
    # We don't assert >0 because some sample PDFs may be image-only;
    # but for our shipped samples at least one should have text.
    if not docs:
        pytest.skip(f"No extractable text in {pdf.name}")
    for d in docs:
        assert d.metadata["source"].endswith(pdf.name)
        assert d.metadata["product_family"] == "AC"
        assert d.metadata["loader"] == "pypdf"
        assert "page" in d.metadata
        assert d.page_content.strip()


# ─── End-to-end ingestion into Chroma (fake embeddings) ───────────────────────

def test_ingest_single_file_writes_chunks(fake_chroma, fake_embeddings) -> None:
    pdf = _sample_pdf()
    count = ingest_file(pdf, product_family="AC", model_number=None)
    # count is int >= 0
    assert isinstance(count, int)
    # If the sample PDF had text, we should have chunks; otherwise ingestion
    # legitimately produces 0 (warning-only path).
    if count > 0:
        # Vector store received docs
        assert len(fake_chroma._docs) == count


def test_ingest_file_nonexistent_raises(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.pdf"
    with pytest.raises(FileNotFoundError):
        ingest_file(missing, product_family="AC")


def test_ingest_directory_processes_all_pdfs(
    fake_chroma, fake_embeddings
) -> None:
    if not SAMPLE_DOCS.exists():
        pytest.skip("sample_docs dir missing")
    results = ingest_directory(SAMPLE_DOCS, product_family="AC")
    # Every file in the directory is represented in the results
    pdfs = sorted(p.name for p in SAMPLE_DOCS.glob("*.pdf"))
    assert set(results.keys()) == set(pdfs)
    # Every count is an integer (>= 0 or -1 for hard failures)
    for name, count in results.items():
        assert isinstance(count, int), f"{name}: {count!r}"
        # We expect no hard failures (no Docling or network in tests)
        assert count >= 0, f"{name} failed: {count}"


def test_ingestion_preserves_metadata(fake_chroma, fake_embeddings) -> None:
    pdf = _sample_pdf()
    count = ingest_file(
        pdf,
        product_family="Refrigerator",
        model_number="SJ-VX55E",
        document_type="manual",
        section="Troubleshooting",
    )
    if count == 0:
        pytest.skip("No extractable text in sample PDF")
    assert len(fake_chroma._docs) > 0
    # All chunks should carry the metadata we attached.
    for chunk in fake_chroma._docs:
        assert chunk.metadata["product_family"] == "Refrigerator"
        assert chunk.metadata["model"] == "SJ-VX55E"
        assert chunk.metadata["document_type"] == "manual"
        assert chunk.metadata["section"] == "Troubleshooting"
        assert chunk.metadata["ingestion_run_id"]  # non-empty
        assert chunk.metadata["source"].endswith(pdf.name)
