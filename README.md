# Sharp India Multi-Agent Support App

Production multi-agent LangGraph application for Sharp India customer support.

## Requirements

- Python 3.11+
- Azure OpenAI resource with `gpt-4.1-mini` (chat) and `text-embedding-3-small` (embeddings) deployed
- Optional: LandingAI API key (for scanned document ingestion), LangSmith API key (for tracing)

## Setup

```bash
cd sharp-agent
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -e ".[dev]"

# Copy and fill in your credentials
copy .env.example .env
# Edit .env with your Azure OpenAI keys
```

## Ingest Documents

```bash
# Ingest a directory of PDFs
sharp-ingest --path ./data/sample_docs --product-family AC

# Ingest a specific file with model number
sharp-ingest --path ./data/ac_manual.pdf --product-family AC --model "AY-A18PE"

# Force LandingAI ADE for scanned documents
sharp-ingest --path ./data/scanned_warranty.pdf --product-family AC --landingai
```

## Run the API

```bash
uvicorn app.api.main:app --reload --port 8000
```

Endpoints:
- `GET  /health` — service health and Chroma doc count
- `POST /api/v1/chat` — customer support chat

### Example chat request

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "C001",
    "thread_id": "sess-001",
    "message": "My AC is not cooling properly. What should I check?",
    "product_family": "AC",
    "model_number": "AY-A18PE"
  }'
```

## Run Tests

```bash
pytest tests/ -v
pytest tests/unit/ -v          # unit tests only (no API/LLM calls)
pytest tests/rag/ -v           # RAG layer tests (no LLM calls)
pytest tests/graph/ -v         # graph routing tests (mocked LLM)
pytest tests/api/ -v           # API smoke tests (mocked graph)
```

## Project Structure

```
sharp-agent/
├── app/
│   ├── config/         # pydantic-settings config
│   ├── schemas/        # all Pydantic models + LangGraph TypedDict
│   ├── rag/            # embeddings, Chroma store, chunker, retriever
│   ├── ingestion/      # LandingAI adapter, Docling loader, pipeline, CLI
│   ├── tools/          # mock repositories (warranty, inventory, scheduling, escalation)
│   ├── agents/         # 7 agents: intent, product, warranty, inventory, scheduling, escalation, response
│   ├── graph/          # LangGraph nodes, router, builder
│   ├── memory/         # customer profile repository
│   ├── api/            # FastAPI app + routes
│   └── evaluation/     # RAGAS evaluators (text metrics only)
├── tests/              # unit, rag, graph, ingestion, api tests
├── data/
│   └── sample_docs/    # drop PDFs here for ingestion
├── pyproject.toml
└── .env.example
```

## Security Notes

- **CVE-2026-6587** (ragas 0.4.3): `MultiModalFaithfulness` has an SSRF vulnerability. This app uses only text-based metrics (`faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`) which are not affected.
- API keys are loaded from `.env` via `pydantic-settings` and never logged or exposed through API responses.

## Recent Fixes & Pending Work

This section captures the bug fixes and gaps that were addressed after the
initial plan was written. All fixes are exercised by tests in this repo.

### Fixed

- **Invalid build backend** (`pyproject.toml`): changed
  `setuptools.backends.legacy:build` to `setuptools.build_meta` so the project
  can be installed via `pip install -e ".[dev]"`.
- **Settings loaded eagerly at import time** (`app/config/settings.py`): settings
  are now lazily instantiated behind `lru_cache`, and credential fields have
  sensible defaults. This means simply importing the module no longer requires
  a populated `.env` — useful for unit tests, IDE tooling, and CI.
- **State field missing from schema** (`app/schemas/models.py`,
  `app/graph/nodes.py`): `SupportGraphState` now declares the internal
  `product_answer` field, and the three nodes that produce it (`product_node`,
  `warranty_node`, `inventory_node`) write to it consistently. Replaces the
  previous `_product_answer` ad-hoc key.
- **Ingestion had no offline path** (`app/ingestion/pipeline.py`): added a
  `pypdf`-based fallback that activates when `langchain_docling` is not
  installed. The loader order is now Docling → pypdf → LandingAI ADE, so the
  sample PDFs in `data/sample_docs/` can be ingested in any environment.
- **Graph test patched the wrong symbol** (`tests/graph/test_graph_routing.py`):
  the patch now targets `app.graph.nodes.classify_intent` (where the symbol
  is *used*), not the source module — `from X import Y` rebinds the name in
  the importer's namespace.

### New tests added

- `tests/conftest.py` — offline fixtures (`FakeChatModel`, `FakeChroma`,
  `FakeEmbeddings`) that let the full LangGraph pipeline run with zero
  network calls.
- `tests/ingestion/test_ingestion_pipeline.py` — verifies pypdf extraction,
  source-hash idempotency, directory ingestion, and metadata preservation
  against the real PDFs in `data/sample_docs/`.
- `tests/graph/test_end_to_end_flow.py` — exercises every intent branch
  (technical, warranty, spare parts, scheduling, escalation, general) plus
  low-confidence escalation end-to-end through the compiled graph.

### Still pending (needs real credentials / services)

These cannot be exercised offline and require operator action:

1. **Live Azure OpenAI end-to-end run** — the e2e tests use a `FakeChatModel`
   with canned responses. The real `classify_intent` / `answer_from_docs` /
   `compose_response` paths need an Azure OpenAI deployment to verify latency,
   token cost, and grounding quality. Run with `SHARP_AGENT_OFFLINE=0 pytest`.
2. **RAGAS text-metric baseline** — `app/evaluation/ragas_eval.py` is wired
   up but has no recorded baseline. After ingesting `data/sample_docs/`, run
   the eval harness against a hand-labelled dataset to record initial scores.
3. **LangSmith dataset + openevals checks** — the `app/evaluation/` layer
   only contains RAGAS today; LangSmith datasets and openevals right-tool /
   correctness probes are not yet implemented.
4. **MCP adapter for warranty / inventory / scheduling** — the abstract
   repositories in `app/tools/` are ready, but no `fastmcp` server adapter
   exists yet. When wired, the mock repos should be swapped behind the same
   interface.
5. **Customer profile persistence** — `app/memory/profile_repo.py` is an
   in-memory dict; a durable adapter (file / DB) is not implemented.

### Test commands

```bash
# Full suite (offline — uses fakes, no Azure/LangSmith/LandingAI calls)
pytest tests/ -v

# Only ingestion / RAG layer (still offline)
pytest tests/ingestion/ tests/rag/ -v

# Force re-enabling real services for live testing
SHARP_AGENT_OFFLINE=0 pytest tests/graph/test_end_to_end_flow.py -v
```
