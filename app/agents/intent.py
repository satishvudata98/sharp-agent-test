"""Intent classification agent using AzureChatOpenAI structured output."""

from __future__ import annotations

import logging
from typing import Optional

from langchain_openai import AzureChatOpenAI
from langsmith import traceable

from app.config.settings import get_settings
from app.schemas.models import IntentEnum, IntentResult

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are an intent classifier for Sharp India customer support.
Classify the customer's message into exactly one of these intents:
- technical: troubleshooting, error codes, how-to questions about Sharp products
- warranty: questions about warranty coverage, claims, or service terms
- spare_parts: requests to check availability or order spare parts
- installation: requests to book or enquire about installation/technician visits
- general: product information, pricing, general company queries
- escalate: abusive language, legal threats, repeated unresolved issues, or clearly out of scope

Return your reasoning briefly.
"""


def _get_llm() -> AzureChatOpenAI:
    s = get_settings()
    return AzureChatOpenAI(
        azure_endpoint=s.azure_openai_endpoint,
        api_key=s.azure_openai_api_key,
        api_version=s.openai_api_version,
        azure_deployment=s.azure_deployment_chat,
        temperature=0,
    )


@traceable(name="agent.intent.classify", run_type="chain")
def classify_intent(
    message: str,
    product_family: Optional[str] = None,
) -> IntentResult:
    """Classify the intent of a customer message."""
    context = f" (product: {product_family})" if product_family else ""
    llm = _get_llm().with_structured_output(IntentResult)
    try:
        result: IntentResult = llm.invoke(
            [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": f"Customer message{context}: {message}"},
            ]
        )
        logger.info("Intent classified: %s (%.2f)", result.intent, result.confidence)
        return result
    except Exception as exc:
        logger.error("Intent classification failed: %s", exc)
        return IntentResult(
            intent=IntentEnum.ESCALATE,
            confidence=0.0,
            reasoning=f"Classification error: {exc}",
        )
