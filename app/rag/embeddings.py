"""Azure OpenAI embeddings factory."""

from __future__ import annotations

from langchain_openai import AzureOpenAIEmbeddings
from app.config.settings import get_settings


def get_embeddings() -> AzureOpenAIEmbeddings:
    """Return a configured AzureOpenAIEmbeddings instance."""
    s = get_settings()
    return AzureOpenAIEmbeddings(
        azure_endpoint=s.azure_openai_endpoint,
        api_key=s.azure_openai_api_key,
        api_version=s.openai_api_version,
        azure_deployment=s.azure_deployment_embed,
    )
