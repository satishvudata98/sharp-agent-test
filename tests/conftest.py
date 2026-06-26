"""Shared test fixtures and offline fakes for end-to-end testing.

These fixtures let us exercise the full LangGraph pipeline, the API layer, and
the ingestion flow without making any real LLM or network calls. Tests that
need real Azure OpenAI/Chroma/LandingAI must be marked explicitly and skipped
when credentials are absent.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import pytest


# ─── Offline-mode flag ────────────────────────────────────────────────────────

OFFLINE = os.environ.get("SHARP_AGENT_OFFLINE", "1") == "1"


@pytest.fixture(autouse=True)
def _offline_environment(tmp_path, monkeypatch):
    """Force every test into offline mode by default.

    Per-test code may opt back into real services by clearing the env vars
    below, but most tests just want to run without hitting Azure or LangSmith.
    """
    if OFFLINE:
        # Prevent any accidental LangSmith tracing
        monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
        monkeypatch.setenv("LANGCHAIN_API_KEY", "")
        # Redirect Chroma persistence to a tmp dir so tests don't pollute the
        # real vector store.
        chroma_dir = tmp_path / "chroma"
        monkeypatch.setenv("CHROMA_PERSIST_DIR", str(chroma_dir))
        monkeypatch.setenv("CHROMA_COLLECTION_NAME", "sharp_support_test")
        # Provide dummy Azure creds so Settings() doesn't blow up when the
        # LLM/embedding factories are instantiated.
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com/")
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")


# ─── Fake embeddings ──────────────────────────────────────────────────────────

class FakeEmbeddings:
    """Deterministic in-memory embeddings — no API calls."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        # Bag-of-words hashed into a fixed-dim vector. Stable across calls.
        vec = [0.0] * self.dim
        for token in text.lower().split():
            vec[hash(token) % self.dim] += 1.0
        # Normalize
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]


# ─── Fake Chroma store ────────────────────────────────────────────────────────

class FakeChroma:
    """Minimal in-memory stand-in for langchain_chroma.Chroma."""

    def __init__(self, embedding_function=None, **_kwargs) -> None:
        self._embedding_function = embedding_function or FakeEmbeddings()
        self._docs: list = []

    def add_documents(self, docs) -> None:
        self._docs.extend(docs)

    def similarity_search_with_score(self, query, k: int = 5, filter=None):
        # Naive lexical scoring — good enough for tests.
        q_tokens = set(query.lower().split())
        scored = []
        for d in self._docs:
            d_tokens = set(d.page_content.lower().split())
            overlap = len(q_tokens & d_tokens)
            if overlap == 0:
                continue
            # Higher score = better match (Chroma returns distance by default,
            # but we use score as "similarity" in our retriever — invert here.)
            score = 1.0 / (1.0 + len(d_tokens) - overlap)
            scored.append((d, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    @property
    def _collection(self):
        return _FakeCollection(len(self._docs))


class _FakeCollection:
    def __init__(self, count: int) -> None:
        self._count = count
        self.name = "fake"

    def count(self) -> int:
        return self._count


# ─── Fake LLM ─────────────────────────────────────────────────────────────────

class FakeChatModel:
    """LangChain-compatible chat model that returns canned responses."""

    def __init__(self, scripted: Optional[dict[type, Any]] = None) -> None:
        # Mapping of (invoke/ainvoke) -> callable that produces the response.
        self.scripted = scripted or {}
        self.invocations: list[dict[str, Any]] = []

    def invoke(self, messages, **_kwargs):
        self.invocations.append({"messages": messages, "kwargs": _kwargs})
        # Default canned response for product knowledge / response synthesis
        content = "Based on the documentation, here is what you need."
        return _FakeAIMessage(content)

    async def ainvoke(self, messages, **_kwargs):
        return self.invoke(messages, **_kwargs)

    def with_structured_output(self, schema):
        # Return a wrapper that ignores schema and yields a canned IntentResult
        # by default; tests can override scripted to return specific values.
        return _FakeStructuredOutput(self, schema)


class _FakeAIMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class _FakeStructuredOutput:
    def __init__(self, parent: FakeChatModel, schema: Any) -> None:
        self._parent = parent
        self._schema = schema

    def invoke(self, messages, **_kwargs):
        self._parent.invocations.append(
            {"schema": self._schema, "messages": messages, "kwargs": _kwargs}
        )
        # Build a minimal valid instance from schema defaults.
        return _make_default(self._schema)


def _make_default(schema: Any) -> Any:
    """Construct a minimal valid Pydantic v2 model with default values."""
    try:
        from pydantic import BaseModel

        if isinstance(schema, type) and issubclass(schema, BaseModel):
            return schema.model_construct()  # bypass validation, fills defaults
    except Exception:
        pass
    return None


# ─── Common fixtures ──────────────────────────────────────────────────────────

@pytest.fixture
def fake_chroma(monkeypatch):
    """Patch get_vector_store to return a FakeChroma instance."""
    from app.rag import store as store_mod
    from app.ingestion import pipeline as ingestion_pipeline_mod

    fake = FakeChroma()
    monkeypatch.setattr(store_mod, "get_vector_store", lambda: fake)
    # pipeline.py imports get_vector_store directly, so patch that symbol too.
    monkeypatch.setattr(ingestion_pipeline_mod, "get_vector_store", lambda: fake)
    # Also patch the import inside product_node / response_node paths.
    monkeypatch.setattr("app.agents.product.get_vector_store", lambda: fake)
    return fake


@pytest.fixture
def fake_embeddings(monkeypatch):
    """Patch the embeddings factory."""
    from app.rag import embeddings as emb_mod

    fake = FakeEmbeddings()
    monkeypatch.setattr(emb_mod, "get_embeddings", lambda: fake)
    monkeypatch.setattr("app.rag.store.get_embeddings", lambda: fake)
    return fake


@pytest.fixture
def fake_llm(monkeypatch):
    """Patch the AzureChatOpenAI factory used by intent/product/response agents."""
    from app.agents import intent as intent_mod
    from app.agents import product as product_mod
    from app.agents import response as response_mod

    fake = FakeChatModel()
    monkeypatch.setattr(intent_mod, "_get_llm", lambda: fake)
    monkeypatch.setattr(product_mod, "_get_llm", lambda: fake)
    monkeypatch.setattr(response_mod, "_get_llm", lambda: fake)
    return fake
