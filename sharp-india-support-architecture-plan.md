# Sharp India Multi-Agent Support App Plan

## Summary And Audit Findings

- Build a production Python app around the training-proven stack: LangGraph, LangChain, Azure OpenAI, Chroma, LandingAI ADE, LangSmith, RAGAS/openevals, and optional MCP adapters.
- **Verified latest stable versions (2026-06-26):** `langchain==1.3.11`, `langchain-openai==1.3.3`, `langgraph==1.2.6`, `pydantic-settings==2.14.2`, `openai==2.44.0`, `langchain-chroma==1.1.0`, `chromadb==1.5.9`, `langsmith==0.9.2`, `ragas==0.4.3`, `fastapi==0.138.1`, `landingai==0.3.49`, `fastmcp==3.4.2`, `docling==2.107.0`, `langchain-docling==2.0.0`, `python-dotenv==1.2.2`; Azure deployments: `gpt-4.1-mini`, `text-embedding-3-small`, `OPENAI_API_VERSION=2025-03-01-preview`.
- **Minimum Python: 3.11** — all current packages dropped Python 3.9 support; 3.10 is minimum but 3.11 is recommended.
- **Breaking changes from notebooks vs current:** (1) `Chroma` import is now `from langchain_chroma import Chroma` — not `langchain_community`; (2) `openai` v2.x is already confirmed in notebooks; langchain-openai 1.3.3 is compatible; (3) `fastmcp` underwent a major v2→v3 restructure in Feb 2026 — verify `/mcp` streamable-http endpoint pattern; (4) `ragas` 0.4.3 has **CVE-2026-6587** (SSRF) in `MultiModalFaithfulness` only — safe to use text metrics; (5) `langchain-community` deprecation warnings will surface — prefer `langchain-core` and package-specific integrations.
- Reusable as-is conceptually: `StateGraph`, conditional edges, `ToolNode`, `tools_condition`, `InMemorySaver` (`from langgraph.checkpoint.memory`), `AzureChatOpenAI`, `AzureOpenAIEmbeddings`, `Chroma` (via `langchain_chroma`), `RecursiveCharacterTextSplitter`, `DoclingLoader` (via `langchain_docling`), `LandingAIADE.parse`, RAGAS text metrics, LangSmith `aevaluate`, and FastMCP `streamable-http`.
- Needs refactoring: Colab `userdata`, global notebook state, hardcoded sample docs, in-memory vector stores, prompt-only classification, untyped state mutation, simulated warranty/scheduling logic, and notebook-style async/test flows.
- Missing for production: typed config, secret loading, structured repositories for warranty/inventory/scheduling, durable vector persistence, API layer, observability, deterministic tests, ingestion CLI, CI eval harness, and clear error/escalation contracts.

## Architecture Decisions

- Standardize first implementation on persistent Chroma because Sharp-specific and multimodal notebooks already used Chroma, it supports metadata filtering better than the FAISS experiments, and it can persist locally before moving to hosted infrastructure.
- Use Azure OpenAI as the default LLM/embedding provider: `AzureChatOpenAI(azure_deployment="gpt-4.1-mini")` and `AzureOpenAIEmbeddings(azure_deployment="text-embedding-3-small")`.
- Use `pydantic-settings` v2 (`BaseSettings` with `SettingsConfigDict(env_file=".env")`) for all config — not raw `python-dotenv`.
- Use typed local mocks for warranty, inventory, and scheduling first. Wrap them behind interfaces so they can later become FastMCP tools or real HTTP clients without changing agents.
- Use LandingAI ADE as the primary scanned/manual ingestion path: `LandingAIADE().parse(document=..., model="dpt-2-latest")`; use `extract(..., model="extract-latest")` only for structured extraction jobs.
- Keep Gemini multimodal and Google file search as secondary, not default, because they were proven but introduce a different provider/runtime retrieval model.
- Avoid `ragas.MultiModalFaithfulness` until CVE-2026-6587 is patched; use only `faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`.

## Key Implementation Design

- RAG: offline ingestion loads PDFs/manuals, extracts text/markdown, chunks with `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index=True)`, stores chunks in Chroma with metadata: product family, model, document type, source, page, section, effective date, and ingestion run id.
- Retrieval: product agent performs metadata pre-filtering when product/model/intent is known, retrieves top `k=5`, then answers only from retrieved context with citations. Warranty dates, stock counts, warehouse distance, and appointment slots come from structured repositories, not vector search.
- Graph topology: `START -> intent_agent -> conditional routing`; route technical/general to product knowledge, warranty claims to warranty plus product context, spare part inquiries to inventory plus product context, installation requests to scheduling plus product context, failures/low confidence to escalation, all terminal branches to response generation, then `END`.
- State schema: `SupportGraphState` is a `TypedDict` (required by LangGraph); Pydantic models used for `SupportRequest`, `AgentResult`, `RetrievedContext`, `WarrantyResult`, `InventoryResult`, `SchedulingResult`, `EscalationResult`, and `SupportResponse` (API boundary only).
- Agents/tools: intent classifier uses `.with_structured_output()` on `AzureChatOpenAI` returning `IntentEnum` plus confidence; product agent uses RAG retriever; warranty tool checks purchase date/product rules; inventory tool checks part stock and nearest warehouse; scheduling tool reserves slots; escalation tool creates a human ticket; response agent composes a concise customer-facing answer with next actions.
- Memory: per-conversation state uses `InMemorySaver` from `langgraph.checkpoint.memory` keyed by `thread_id`; long-term customer profile/history uses a repository keyed by `customer_id`, initially a mock dict store replaceable with a durable adapter later.
- LangSmith/eval: trace graph runs, agent calls, tool inputs/outputs, retrieval docs, final answer, escalation reason, and errors. Use LangSmith datasets for intent routing, tool selection, grounded answer quality, escalation correctness, and RAG answer quality. Use RAGAS text metrics only (see CVE note above); use openevals for correctness and right-tool checks.

## Folder Structure

- `app/config/`: `pydantic-settings` config, logging setup.
- `app/schemas/`: `IntentEnum`, `SupportRequest`, `SupportGraphState` (TypedDict), all result models, `SupportResponse`.
- `app/graph/`: LangGraph `StateGraph` builder, routing functions, state transitions, error/escalation paths.
- `app/agents/`: intent, product knowledge, warranty, inventory, scheduling, escalation, response agents.
- `app/tools/`: typed repository interfaces plus mock adapters; later MCP/HTTP adapters fit here.
- `app/rag/`: `AzureOpenAIEmbeddings`, `Chroma` (via `langchain_chroma`), `RecursiveCharacterTextSplitter`, retriever with metadata filters, citation formatter.
- `app/ingestion/`: LandingAI ADE adapter, `langchain_docling` loader, metadata normalization (idempotent by source hash), CLI entrypoint.
- `app/memory/`: `InMemorySaver` checkpoint wrapper, customer profile/history mock repository.
- `app/api/`: FastAPI routes for `/chat`, `/health`, `/ingest`, admin utilities.
- `app/evaluation/`: LangSmith dataset helpers, RAGAS text-only evaluators, CI evaluation runner.
- `tests/`: unit, RAG, graph, ingestion, and API tests.

## Test Plan

- Unit tests: intent labels, route mapping, warranty eligibility date boundaries, inventory nearest warehouse selection, scheduling slot booking/conflicts, escalation triggers, response synthesis with missing data.
- RAG tests: chunk metadata preservation, Chroma persistence, retrieval by model/product filters, no-answer behavior when context is absent, citation formatting.
- Graph tests: each intent follows the expected path; tool failures go to escalation or graceful fallback; low-confidence intent requests clarification; final response always contains the right next action.
- Ingestion tests: digital PDF path, scanned/manual LandingAI path using recorded fixtures, image/table markdown preservation, idempotent re-ingestion by source hash.
- Evaluation tests: LangSmith/openevals right-tool and correctness datasets; RAGAS text metrics batch with `batch_size=1`; fail CI only on smoke thresholds initially, then tighten once baseline scores are recorded.

## Implementation Status

- **Approved for implementation 2026-06-26.**
- Implementation root: `e:\Training\sharp-agent\`
- Build order: Phase 0 (scaffold) → Phase 1 (config+schemas) → Phase 2 (RAG) → Phase 3 (ingestion) || Phase 4 (mocks) → Phase 5 (agents) → Phase 6 (graph) || Phase 7 (memory) → Phase 8 (API) → Phase 9 (eval) → Phase 10 (tests alongside each phase).

## Assumptions

- **Defaults confirmed:** persistent Chroma, typed local mocks first, LandingAI ADE primary OCR/VLM path, Python 3.11.
- `pydantic-settings` (not raw `python-dotenv`) used for all config loading.
- `from langchain_chroma import Chroma` — not `langchain_community.vectorstores`.
- `ragas.MultiModalFaithfulness` excluded from evaluation due to CVE-2026-6587 (SSRF); use text metrics only.
- The hosted Sharp MCP URL from training is treated as optional integration, not a hard dependency for v1.
- Gemini multimodal and Google file search excluded from v1 scope.

---

## UI & Persistent Chat History (Added 2026-06-26)

### Problem Statement

The original backend used `MemorySaver` (in-RAM LangGraph checkpointer) with no persistent conversation store and no frontend. The `SupportGraphState` held only a single `message` string, meaning the LLM never saw prior turns. History was lost on every server restart.

### Solution — Phase UI-1: Persistent History Backend

All changes are **additive** — existing agents, graph, RAG, and ingestion are untouched.

**New files:**
- `app/memory/conversation_store.py` — SQLite-backed store (Python stdlib `sqlite3`, zero new deps). Tables: `threads(thread_id, customer_id, title, created_at, updated_at)` and `turns(id, thread_id, role, content, created_at)`. DB file: `./data/conversations.db` (configurable).
- `app/api/routes/history.py` — three REST endpoints:
  - `GET /api/v1/threads/{customer_id}` — thread list for sidebar
  - `POST /api/v1/threads` — create new thread, returns `thread_id`
  - `GET /api/v1/history/{thread_id}` — all turns oldest-first

**Updated files:**
- `app/config/settings.py` — added `conversation_db_path: str = "./data/conversations.db"`
- `app/schemas/models.py` — added `messages: Annotated[list[dict], operator.add]` to `SupportGraphState`; added `ChatTurn`, `ThreadInfo`, `NewThreadResponse` response models
- `app/api/routes/chat.py` — loads prior turns from SQLite → passes as `messages` in `input_state`; saves both `user` and `assistant` turns after each invocation; auto-titles thread from first message
- `app/api/main.py` — initialises `ConversationStore` in lifespan (`app.state.conv_store`); includes `history_router`; mounts `ui/` as static files (catch-all, after API routes)

### Solution — Phase UI-2: ChatGPT-like Frontend

**New files:**
- `ui/index.html` — single-file vanilla HTML/CSS/JS, **no build step, no Node.js, zero new Python deps**. Served by FastAPI `StaticFiles` on the same port as the API.

**UI features:**
- Dark left sidebar (260 px): Sharp logo area, "New Chat" button, threads grouped by Today / Yesterday / Last 7 Days / Older
- Main chat area: user bubbles (right, green) and assistant bubbles (left, grey) with citations, next-steps block, and escalation badge
- Auto-resizing textarea input; Enter to send, Shift+Enter for newline
- Typing indicator (three-dot bounce) while waiting for API response
- `customer_id` auto-generated as UUID and stored in `localStorage`
- Thread titles set from the first user message (≤ 80 chars)
- On load: auto-opens the most recent thread

**Access:** `http://localhost:8000` after starting the server.

### Architecture Decisions

- **Vanilla HTML/JS/CSS** over React/Streamlit — zero new dependencies, single file, full styling control, served directly by FastAPI
- **SQLite via stdlib** — no pip additions; straightforward migration path to Postgres by swapping `ConversationStore` adapter
- `messages` field in `SupportGraphState` uses `Annotated[list[dict], operator.add]` so LangGraph accumulates turns correctly across checkpoints
- UI mounted last in `main.py` as a `StaticFiles` catch-all so API routes take priority

### New API Endpoints Summary

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/v1/threads/{customer_id}` | List threads (sidebar) |
| POST | `/api/v1/threads` | Create new thread |
| GET | `/api/v1/history/{thread_id}` | Load turn history |
| GET | `/` | Serve UI (index.html) |

### Out of Scope (future work)

- Auth / user accounts
- Streaming responses (SSE)
- Mobile-responsive deep polish
- Dark / light mode toggle
- LandingAI or LangSmith UI integrations
