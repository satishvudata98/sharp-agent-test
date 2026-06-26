"""Core ingestion pipeline — loads, chunks, deduplicates, and stores documents.

Loader resolution order (digital PDFs):
  1. langchain-docling (best fidelity, structure-aware)
  2. pypdf (lightweight fallback, available in test/CI environments)
  3. LandingAI ADE (only if --landingai is passed or for clearly scanned PDFs)

The pypdf fallback exists so that the sample-docs path can be exercised in
environments where Docling and LandingAI are not installed (e.g. CI, unit
tests, developer laptops without heavy native deps).
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Optional

from langchain_core.documents import Document

from app.rag.chunker import chunk_documents
from app.rag.store import add_documents, get_vector_store
from app.ingestion.landingai_adapter import parse_with_landingai

logger = logging.getLogger(__name__)


def _compute_source_hash(path: Path) -> str:
    """SHA-256 of file contents — used for idempotent ingestion."""
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()[:16]


def _load_with_docling(path: Path, metadata: dict) -> list[Document]:
    """Load a digital (text-layer) PDF using langchain-docling."""
    try:
        from langchain_docling import DoclingLoader  # type: ignore[import]

        loader = DoclingLoader(str(path))
        docs = loader.load()
        for doc in docs:
            doc.metadata.update({**metadata, "source": str(path), "loader": "docling"})
        return docs
    except ImportError:
        logger.debug("langchain_docling not available")
        return []
    except Exception as exc:
        logger.warning("Docling load failed for %s: %s", path, exc)
        return []


def _load_with_pypdf(path: Path, metadata: dict) -> list[Document]:
    """Lightweight pypdf-based PDF loader (offline fallback).

    Produces one Document per page with `page` metadata set to the 1-based
    page number. Used when Docling and LandingAI are unavailable.
    """
    try:
        from pypdf import PdfReader  # type: ignore[import]
    except ImportError:
        logger.debug("pypdf not available")
        return []

    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        logger.warning("pypdf failed to open %s: %s", path, exc)
        return []

    docs: list[Document] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:
            logger.debug("pypdf page %d extract failed: %s", i, exc)
            text = ""
        if not text.strip():
            continue
        docs.append(
            Document(
                page_content=text,
                metadata={
                    **metadata,
                    "source": str(path),
                    "loader": "pypdf",
                    "page": i,
                },
            )
        )
    return docs


def _load_digital_pdf(path: Path, metadata: dict) -> list[Document]:
    """Try Docling first, then pypdf fallback. Returns [] only if all fail."""
    docs = _load_with_docling(path, metadata)
    if docs:
        return docs
    logger.info("Docling returned nothing for %s; trying pypdf fallback", path)
    return _load_with_pypdf(path, metadata)


def ingest_file(
    file_path: str | Path,
    *,
    product_family: str,
    model_number: Optional[str] = None,
    document_type: str = "manual",
    section: Optional[str] = None,
    effective_date: Optional[str] = None,
    force_landingai: bool = False,
) -> int:
    """Ingest a single file into Chroma. Returns number of chunks stored."""
    path = Path(file_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    run_id = _compute_source_hash(path)
    metadata: dict = {
        "product_family": product_family,
        "model": model_number or "",
        "document_type": document_type,
        "section": section or "",
        "effective_date": effective_date or "",
        "ingestion_run_id": run_id,
    }

    # Default path: prefer local digital extractors (Docling -> pypdf).
    # LandingAI is used only when explicitly forced or as a final fallback.
    if force_landingai:
        docs = parse_with_landingai(path, metadata)
    else:
        docs = _load_digital_pdf(path, metadata)
        if not docs:
            logger.info("Local extractors empty for %s; trying LandingAI", path)
            docs = parse_with_landingai(path, metadata)

    if not docs:
        logger.warning("No content extracted from %s", path)
        return 0

    chunks = chunk_documents(docs)
    store = get_vector_store()
    add_documents(chunks, store)
    logger.info("Ingested %s → %d chunks (run_id=%s)", path.name, len(chunks), run_id)
    return len(chunks)


def ingest_directory(
    directory: str | Path,
    *,
    product_family: str,
    model_number: Optional[str] = None,
    document_type: str = "manual",
    glob: str = "**/*.pdf",
) -> dict[str, int]:
    """Ingest all matching files in a directory. Returns {filename: chunk_count}."""
    base = Path(directory).resolve()
    results: dict[str, int] = {}
    for file in sorted(base.glob(glob)):
        try:
            count = ingest_file(
                file,
                product_family=product_family,
                model_number=model_number,
                document_type=document_type,
            )
            results[file.name] = count
        except Exception as exc:
            logger.error("Failed to ingest %s: %s", file, exc)
            results[file.name] = -1
    return results
