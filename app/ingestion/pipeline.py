"""Core ingestion pipeline — loads, chunks, deduplicates, and stores documents."""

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

_SCANNED_EXTENSIONS = {".pdf"}  # can expand to .tiff, .jpg etc.


def _compute_source_hash(path: Path) -> str:
    """SHA-256 of file contents — used for idempotent ingestion."""
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()[:16]


def _load_digital_pdf(path: Path, metadata: dict) -> list[Document]:
    """Load a digital (text-layer) PDF using langchain-docling."""
    try:
        from langchain_docling import DoclingLoader  # type: ignore[import]

        loader = DoclingLoader(str(path))
        docs = loader.load()
        for doc in docs:
            doc.metadata.update({**metadata, "source": str(path), "loader": "docling"})
        return docs
    except Exception as exc:
        logger.error("Docling load failed for %s: %s", path, exc)
        return []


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

    # Choose loader: LandingAI for scanned docs, Docling for digital
    if force_landingai or path.suffix.lower() not in _SCANNED_EXTENSIONS:
        docs = _load_digital_pdf(path, metadata)
        if not docs:
            # Fallback to LandingAI if Docling returns nothing
            logger.info("Falling back to LandingAI for %s", path)
            docs = parse_with_landingai(path, metadata)
    else:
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
