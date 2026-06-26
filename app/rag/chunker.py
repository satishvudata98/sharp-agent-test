"""Text chunking for document ingestion."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    add_start_index=True,
)


def chunk_documents(docs: list[Document]) -> list[Document]:
    """Split documents into overlapping chunks, preserving metadata."""
    return _SPLITTER.split_documents(docs)
