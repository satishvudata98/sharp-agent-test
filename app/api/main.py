"""FastAPI application entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.config.settings import get_settings
from app.graph.builder import build_graph
from app.memory.conversation_store import ConversationStore


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    # Build and cache the LangGraph graph
    app.state.graph = build_graph()
    # Init persistent conversation store
    app.state.conv_store = ConversationStore(db_path=settings.conversation_db_path)
    yield
    # Cleanup (nothing needed for InMemorySaver or SQLite)


def create_app() -> FastAPI:
    app = FastAPI(
        title="Sharp India Multi-Agent Support API",
        version="0.1.0",
        lifespan=lifespan,
    )

    from app.api.routes.chat import router as chat_router
    from app.api.routes.health import router as health_router
    from app.api.routes.history import router as history_router
    from app.api.routes.ingest import router as ingest_router

    app.include_router(chat_router, prefix="/api/v1")
    app.include_router(history_router, prefix="/api/v1")
    app.include_router(ingest_router, prefix="/api/v1")
    app.include_router(health_router)

    # Serve the UI — must be mounted LAST (catch-all static handler)
    import os
    ui_dir = os.path.join(os.path.dirname(__file__), "..", "..", "ui")
    ui_dir = os.path.normpath(ui_dir)
    if os.path.isdir(ui_dir):
        app.mount("/", StaticFiles(directory=ui_dir, html=True), name="ui")

    return app


app = create_app()
