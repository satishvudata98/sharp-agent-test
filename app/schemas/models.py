"""All Pydantic models and TypedDicts used across the application."""

from __future__ import annotations

import enum
import operator
from typing import Annotated, Any, Optional
from pydantic import BaseModel, Field


# ─── Enums ────────────────────────────────────────────────────────────────────


class IntentEnum(str, enum.Enum):
    TECHNICAL = "technical"
    WARRANTY = "warranty"
    SPARE_PARTS = "spare_parts"
    INSTALLATION = "installation"
    GENERAL = "general"
    ESCALATE = "escalate"  # low-confidence or explicit request


# ─── API boundary models ───────────────────────────────────────────────────────


class SupportRequest(BaseModel):
    customer_id: str = Field(..., description="Unique customer identifier")
    thread_id: str = Field(..., description="Conversation thread for LangGraph checkpointing")
    message: str = Field(..., description="Customer's message or question")
    product_family: Optional[str] = Field(None, description="Product line, e.g. 'AC', 'Refrigerator'")
    model_number: Optional[str] = Field(None, description="Specific model number if known")


class SupportResponse(BaseModel):
    thread_id: str
    answer: str
    next_actions: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    intent: Optional[IntentEnum] = None
    escalated: bool = False
    escalation_ticket_id: Optional[str] = None


# ─── Sub-result models ─────────────────────────────────────────────────────────


class RetrievedContext(BaseModel):
    content: str
    source: str
    page: Optional[int] = None
    section: Optional[str] = None
    score: float = 0.0


class AgentResult(BaseModel):
    agent: str
    output: str
    success: bool = True
    error: Optional[str] = None


class WarrantyResult(BaseModel):
    covered: bool
    warranty_end_date: Optional[str] = None
    reason: str = ""


class InventoryResult(BaseModel):
    part_name: str
    in_stock: bool
    quantity: int = 0
    nearest_warehouse: Optional[str] = None
    estimated_delivery_days: Optional[int] = None


class SchedulingResult(BaseModel):
    booked: bool
    slot: Optional[str] = None
    technician_name: Optional[str] = None
    ticket_id: Optional[str] = None
    reason: str = ""


class EscalationResult(BaseModel):
    ticket_id: str
    reason: str
    priority: str = "normal"


class IntentResult(BaseModel):
    intent: IntentEnum
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = ""


# ─── LangGraph state ──────────────────────────────────────────────────────────


from typing import TypedDict  # noqa: E402 — after models to avoid circular


# ─── History API response models ──────────────────────────────────────────────

class ChatTurn(BaseModel):
    role: str
    content: str
    created_at: str
    next_actions: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    escalated: bool = False
    escalation_ticket_id: Optional[str] = None


class ThreadInfo(BaseModel):
    thread_id: str
    title: str
    created_at: str
    updated_at: str


class NewThreadResponse(BaseModel):
    thread_id: str


# ─── LangGraph state ──────────────────────────────────────────────────────────


class SupportGraphState(TypedDict, total=False):
    """State flowing through the LangGraph graph.

    All fields are optional (total=False) so nodes only write what they produce.
    """
    # Input
    customer_id: str
    thread_id: str
    message: str
    product_family: Optional[str]
    model_number: Optional[str]
    # Accumulated conversation turns (role/content dicts) for multi-turn LLM context
    messages: Annotated[list[dict], operator.add]

    # Intent classification
    intent: Optional[IntentEnum]
    intent_confidence: float

    # Retrieved knowledge
    retrieved_contexts: list[RetrievedContext]
    # Working buffer for the RAG-grounded answer; consumed by response_node.
    # Underscore prefix marks it as internal (not part of API contract).
    product_answer: Optional[str]

    # Sub-agent results
    warranty_result: Optional[WarrantyResult]
    inventory_result: Optional[InventoryResult]
    scheduling_result: Optional[SchedulingResult]
    escalation_result: Optional[EscalationResult]

    # Final response
    answer: str
    next_actions: list[str]
    citations: list[str]
    escalated: bool

    # Error tracking
    errors: list[str]
