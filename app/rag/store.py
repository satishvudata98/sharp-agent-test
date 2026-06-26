"""Chroma vector store — persistent, with metadata filtering support."""

from __future__ import annotations

import logging
from typing import Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.config.settings import get_settings
from app.rag.embeddings import get_embeddings

logger = logging.getLogger(__name__)


def get_vector_store() -> Chroma:
    """Return (or create) the persistent Chroma collection."""
    s = get_settings()
    store = Chroma(
        collection_name=s.chroma_collection_name,
        embedding_function=get_embeddings(),
        persist_directory=s.chroma_persist_dir,
    )
    logger.info(
        "Chroma store ready — collection=%s persist_dir=%s",
        s.chroma_collection_name,
        s.chroma_persist_dir,
    )
    return store


def add_documents(docs: list[Document], store: Optional[Chroma] = None) -> None:
    """Add documents to the vector store (creates store if not provided)."""
    if store is None:
        store = get_vector_store()
    store.add_documents(docs)
    logger.info("Added %d documents to Chroma", len(docs))
