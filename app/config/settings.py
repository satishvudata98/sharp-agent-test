"""Application configuration loaded from environment / .env file."""

from __future__ import annotations

import logging
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Azure OpenAI
    azure_openai_endpoint: str
    azure_openai_api_key: str
    openai_api_version: str = "2025-03-01-preview"
    azure_deployment_chat: str = "gpt-4.1-mini"
    azure_deployment_embed: str = "text-embedding-3-small"

    # Chroma
    chroma_persist_dir: str = "./data/chroma_db"
    chroma_collection_name: str = "sharp_support_docs"

    # LangSmith
    langchain_api_key: str = ""
    langchain_project: str = "sharp-india-support"
    langchain_tracing_v2: bool = True

    # LandingAI
    landing_ai_api_key: str = ""

    # App
    log_level: str = "INFO"
    intent_confidence_threshold: float = 0.6


def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return _settings


def configure_logging(settings: Settings) -> None:
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )


_settings = Settings()
configure_logging(_settings)
