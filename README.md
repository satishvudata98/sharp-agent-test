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
