"""Conversation history and thread management routes."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException, Request

from app.schemas.models import ChatTurn, NewThreadResponse, ThreadInfo

router = APIRouter()


@router.get("/threads/{customer_id}", response_model=list[ThreadInfo])
async def list_threads(customer_id: str, request: Request) -> list[ThreadInfo]:
    """Return all conversation threads for a customer, newest first."""
    store = request.app.state.conv_store
    rows = store.list_threads(customer_id)
    return [ThreadInfo(**r) for r in rows]


@router.post("/threads", response_model=NewThreadResponse, status_code=201)
async def create_thread(request: Request) -> NewThreadResponse:
    """Create a new empty thread. customer_id comes from query param or defaults."""
    body = await request.json()
    customer_id: str = body.get("customer_id", "anonymous")
    thread_id: str = body.get("thread_id") or str(uuid.uuid4())
    store = request.app.state.conv_store
    store.create_thread(customer_id=customer_id, thread_id=thread_id)
    return NewThreadResponse(thread_id=thread_id)


@router.get("/history/{thread_id}", response_model=list[ChatTurn])
async def get_history(thread_id: str, request: Request) -> list[ChatTurn]:
    """Return all turns for a given thread ordered oldest-first."""
    store = request.app.state.conv_store
    thread = store.get_thread(thread_id)
    if thread is None:
        raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found")
    rows = store.get_history(thread_id)
    return [ChatTurn(**r) for r in rows]
