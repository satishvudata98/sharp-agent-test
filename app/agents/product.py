"""Product knowledge agent — answers questions from RAG context."""

from __future__ import annotations

import logging
from typing import Optional

from langchain_openai import AzureChatOpenAI
from langsmith import traceable

from app.config.settings import get_settings
from app.rag.retriever import format_context_block, format_citations, retrieve
from app.rag.store import get_vector_store
from app.schemas.models import RetrievedContext

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are a Sharp India product support specialist.
Answer the customer's question using ONLY the provided documentation excerpts.
If the documentation does not contain enough information, say so clearly — do not guess.
Be concise, accurate, and reference the sources (e.g. "According to source 2...").
"""


def _get_llm() -> AzureChatOpenAI:
    s = get_settings()
    return AzureChatOpenAI(
        azure_endpoint=s.azure_openai_endpoint,
        api_key=s.azure_openai_api_key,
        api_version=s.openai_api_version,
        azure_deployment=s.azure_deployment_chat,
        temperature=0,
        max_tokens=1024,
    )


@traceable(name="agent.product.answer_from_docs", run_type="chain")
def answer_from_docs(
    question: str,
    product_family: Optional[str] = None,
    model_number: Optional[str] = None,
) -> tuple[str, list[RetrievedContext]]:
    """Retrieve relevant docs and generate a grounded answer.

    Returns (answer_text, retrieved_contexts).
    """
    store = get_vector_store()
    contexts = retrieve(question, store, product_family=product_family, model_number=model_number)
    context_block = format_context_block(contexts)

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Documentation:\n{context_block}\n\n"
                f"Customer question: {question}"
            ),
        },
    ]

    try:
        response = _get_llm().invoke(messages)
        answer = response.content if hasattr(response, "content") else str(response)
    except Exception as exc:
        logger.error("Product knowledge LLM call failed: %s", exc)
        answer = "I'm unable to retrieve the product information right now. Please try again or contact support."

    return answer, contexts
