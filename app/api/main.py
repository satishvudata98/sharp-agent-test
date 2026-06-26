"""FastAPI application entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.graph.builder import build_graph


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build and cache the graph on startup
    app.state.graph = build_graph()
    yield
    # Cleanup (nothing needed for InMemorySaver)


def create_app() -> FastAPI:
    app = FastAPI(
        title="Sharp India Multi-Agent Support API",
        version="0.1.0",
        lifespan=lifespan,
    )

    from app.api.routes.chat import router as chat_router
    from app.api.routes.health import router as health_router

    app.include_router(chat_router, prefix="/api/v1")
    app.include_router(health_router)

    return app


app = create_app()
