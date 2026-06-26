"""Application configuration loaded from environment / .env file.

Settings are lazy-loaded so that simply importing this module does not require
all environment variables to be present — useful for unit tests, tooling, and
CI environments where credentials may not be configured.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Azure OpenAI
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    openai_api_version: str = "2025-03-01-preview"
    azure_deployment_chat: str = "gpt-4.1-mini"
    azure_deployment_embed: str = "text-embedding-3-small"

    # Chroma
    chroma_persist_dir: str = "./data/chroma_db"
    chroma_collection_name: str = "sharp_support_docs"

    # LangSmith
    langchain_api_key: str = ""
    langsmith_api_key: str = ""
    langchain_project: str = "sharp-india-support-agent-v1"
    langchain_tracing_v2: bool = False
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    # LandingAI
    landing_ai_api_key: str = ""

    # Conversation history
    conversation_db_path: str = "./data/conversations.db"

    # App
    log_level: str = "INFO"
    intent_confidence_threshold: float = 0.6


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance.

    Lazily instantiated so importing this module never crashes, even when
    required env vars are absent. Callers that need real credentials (e.g.
    the LLM/embeddings factories) should still validate that the relevant
    fields are populated.
    """
    settings = Settings()
    configure_logging(settings)
    configure_langsmith(settings)
    return settings


def configure_logging(settings: Settings) -> None:
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )


def configure_langsmith(settings: Settings) -> None:
    """Apply LangSmith tracing config to process env for LangChain runtime."""
    api_key = settings.langchain_api_key or settings.langsmith_api_key
    if api_key:
        os.environ["LANGCHAIN_API_KEY"] = api_key
        os.environ["LANGSMITH_API_KEY"] = api_key
    if settings.langchain_project:
        os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project
        os.environ["LANGSMITH_PROJECT"] = settings.langchain_project
    if settings.langsmith_endpoint:
        os.environ["LANGSMITH_ENDPOINT"] = settings.langsmith_endpoint
    os.environ["LANGCHAIN_TRACING_V2"] = "true" if settings.langchain_tracing_v2 else "false"
    os.environ["LANGSMITH_TRACING"] = "true" if settings.langchain_tracing_v2 else "false"


def has_azure_credentials(settings: Settings | None = None) -> bool:
    """Return True if Azure OpenAI endpoint + key are present."""
    s = settings or get_settings()
    return bool(s.azure_openai_endpoint and s.azure_openai_api_key)


def has_landingai_credentials(settings: Settings | None = None) -> bool:
    """Return True if LandingAI API key is present."""
    s = settings or get_settings()
    return bool(s.landing_ai_api_key)
