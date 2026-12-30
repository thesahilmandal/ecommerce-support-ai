from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.router import IntentName, RouteTier


class TokenUsage(BaseModel):
    """Normalized token accounting persisted in ExecutionTrace."""

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class RetrievedChunkTrace(BaseModel):
    """Structured telemetry for one policy chunk returned by hybrid search."""

    section_id: str
    section_title: str = ""
    snippet: str
    rrf_score: float | None = None
    rerank_score: float | None = None
    passed_refusal_gate: bool


class ToolCallTrace(BaseModel):
    """PII-safe audit record of one tool call executed during a turn."""

    step: int = Field(ge=1)
    tool_call_id: str
    name: str
    masked_args: dict[str, Any] = Field(default_factory=dict)
    ok: bool
    status: Literal["ok", "validation_error", "execution_error"]
    verdict: str | None = None
    error_message: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)


class StageLatenciesMs(BaseModel):
    """Per-stage wall-clock latency breakdown in milliseconds."""

    router: float = Field(default=0.0, ge=0.0)
    retrieval: float = Field(default=0.0, ge=0.0)
    tool_exec: float = Field(default=0.0, ge=0.0)
    llm: float = Field(default=0.0, ge=0.0)
    total: float = Field(default=0.0, ge=0.0)


class ExecutionTrace(BaseModel):
    """Unified, PII-masked audit trace persisted to Postgres audit_logs for every turn."""

    trace_id: str
    session_id: str
    customer_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    user_message_masked: str = ""
    assistant_reply_masked: str = ""
    intent: IntentName
    intent_confidence: float = Field(ge=0.0, le=1.0)
    route_tier: RouteTier
    model_used: str
    safety_flags: list[str] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunkTrace] = Field(default_factory=list)
    tools_called: list[ToolCallTrace] = Field(default_factory=list)
    guardrail_outcomes: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    refusal_gate_triggered: bool = False
    steps_taken: int = Field(default=0, ge=0)
    stage_latencies_ms: StageLatenciesMs = Field(default_factory=StageLatenciesMs)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)


class ChatRequest(BaseModel):
    """Incoming payload for POST /api/chat."""

    model_config = ConfigDict(str_strip_whitespace=True)

    session_id: str = Field(
        min_length=1,
        max_length=64,
        description="Client conversation session identifier.",
    )
    message: str = Field(
        min_length=1,
        max_length=4000,
        description="Customer support message.",
    )


class ChatResponse(BaseModel):
    """Response payload for POST /api/chat."""

    reply: str
    session_id: str
    trace_id: str
    trace: ExecutionTrace


class SessionMessageItem(BaseModel):
    """Single conversation message returned by GET /api/sessions/{session_id}."""

    message_id: int
    role: Literal["user", "assistant", "system", "tool"]
    content: str
    created_at: datetime


class SessionHistoryResponse(BaseModel):
    """Response payload for GET /api/sessions/{session_id}."""

    session_id: str
    customer_id: str
    message_count: int = Field(ge=0)
    messages: list[SessionMessageItem] = Field(default_factory=list)


class TraceRecordResponse(BaseModel):
    """Response payload for GET /api/traces/{trace_id}."""

    trace_id: str
    session_id: str | None = None
    customer_id: str
    created_at: datetime
    trace: ExecutionTrace


class DemoCustomer(BaseModel):
    """Seeded demo persona entry returned by GET /api/demo/customers."""

    customer_id: str
    name: str
    tier: str
    persona_label: str
    scenario_summary: str
    sample_prompt: str


class DemoCustomersResponse(BaseModel):
    """Response payload for GET /api/demo/customers."""

    customers: list[DemoCustomer]


class SubsystemHealth(BaseModel):
    """Health details for a single backend dependency."""

    status: Literal["healthy", "unhealthy"]
    detail: str


class HealthResponse(BaseModel):
    """Response payload for GET /api/health."""

    status: Literal["healthy", "degraded"]
    database: SubsystemHealth
    ml_models: SubsystemHealth
    ollama: SubsystemHealth
