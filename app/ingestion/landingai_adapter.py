"""LandingAI ADE adapter for scanned/manual document ingestion."""

from __future__ import annotations

import logging
from pathlib import Path

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def parse_with_landingai(
    file_path: str | Path,
    metadata: dict,
) -> list[Document]:
    """Parse a document with LandingAI ADE (dpt-2-latest model).

    Falls back gracefully if the LandingAI SDK is not installed or the API key
    is missing — returns an empty list with a warning so ingestion continues
    with other loaders.
    """
    try:
        from landingai.pipeline.frameset import FrameSet  # noqa: F401 — presence check
        from landingai.predict import Predictor  # noqa: F401 — presence check
        # Use the ADE document parser
        from landingai.agentic.document import LandingAIADE  # type: ignore[import]

        ade = LandingAIADE()
        result = ade.parse(document=str(file_path), model="dpt-2-latest")
        text = result.get("markdown") or result.get("text") or ""
        if not text:
            logger.warning("LandingAI returned empty result for %s", file_path)
            return []
        doc = Document(page_content=text, metadata={**metadata, "source": str(file_path), "loader": "landingai"})
        return [doc]
    except ImportError:
        logger.warning("landingai package not available; skipping LandingAI path for %s", file_path)
        return []
    except Exception as exc:
        logger.error("LandingAI parse failed for %s: %s", file_path, exc)
        return []
