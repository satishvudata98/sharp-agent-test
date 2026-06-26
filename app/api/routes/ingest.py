"""Document ingestion endpoint."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.ingestion.pipeline import ingest_file
from app.rag.store import get_vector_store

router = APIRouter()


class IngestFileResult(BaseModel):
    filename: str
    chunks: int = 0
    success: bool = True
    error: str | None = None


class IngestResponse(BaseModel):
    product_family: str
    model_number: str | None = None
    document_type: str
    total_files: int
    total_chunks: int
    doc_count: int = Field(description="Current number of vectors in Chroma collection")
    results: list[IngestFileResult]


@router.post("/ingest", response_model=IngestResponse)
async def ingest_documents(
    files: list[UploadFile] = File(...),
    product_family: str = Form(...),
    model_number: str | None = Form(None),
    document_type: str = Form("manual"),
    force_landingai: bool = Form(False),
) -> IngestResponse:
    """Ingest uploaded documents into the Chroma vector store."""
    if not files:
        raise HTTPException(status_code=400, detail="No files were uploaded")

    total_chunks = 0
    results: list[IngestFileResult] = []

    for upload in files:
        tmp_name: str | None = None
        filename = upload.filename or "uploaded-document.pdf"

        try:
            suffix = Path(filename).suffix or ".pdf"
            with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                content = await upload.read()
                if not content:
                    raise ValueError("Uploaded file is empty")
                tmp.write(content)
                tmp_name = tmp.name

            chunks = ingest_file(
                tmp_name,
                product_family=product_family,
                model_number=model_number,
                document_type=document_type,
                force_landingai=force_landingai,
            )
            total_chunks += chunks
            results.append(IngestFileResult(filename=filename, chunks=chunks, success=True))
        except Exception as exc:
            results.append(
                IngestFileResult(filename=filename, chunks=0, success=False, error=str(exc))
            )
        finally:
            await upload.close()
            if tmp_name and os.path.exists(tmp_name):
                os.remove(tmp_name)

    try:
        doc_count = get_vector_store()._collection.count()
    except Exception:
        doc_count = -1

    return IngestResponse(
        product_family=product_family,
        model_number=model_number,
        document_type=document_type,
        total_files=len(files),
        total_chunks=total_chunks,
        doc_count=doc_count,
        results=results,
    )
