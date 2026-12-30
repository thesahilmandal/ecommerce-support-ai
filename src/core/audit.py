import json
from collections.abc import Sequence
from datetime import datetime
from typing import Any, Literal
from uuid import uuid4

from psycopg.types.json import Jsonb
from pydantic import BaseModel

from src.api.schemas import (
    ExecutionTrace,
    RetrievedChunkTrace,
    StageLatenciesMs,
    TokenUsage,
    ToolCallTrace,
)
from src.core.db import get_connection, get_transaction
from src.core.pii import mask_pii_in_data, mask_pii_text
from src.router import IntentName, RouteTier

MAX_SNIPPET_CHARS = 240

_NON_PII_STRUCTURAL_KEYS = frozenset(
    {
        "trace_id",
        "session_id",
        "customer_id",
        "tool_call_id",
        "created_at",
        "model_used",
        "intent",
        "route_tier",
        "section_id",
    }
)


class AuditLogRecord(BaseModel):
    """Row retrieved from Postgres audit_logs for GET /api/traces/{trace_id}."""

    trace_id: str
    session_id: str | None = None
    customer_id: str
    created_at: datetime
    trace: ExecutionTrace


def generate_trace_id() -> str:
    """Generate a concise, collision-resistant audit trace identifier."""
    return f"TRC-{uuid4().hex[:12].upper()}"


def _truncate_snippet(content: str, max_chars: int = MAX_SNIPPET_CHARS) -> str:
    cleaned = " ".join(content.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def _parse_masked_args(raw_arguments: str) -> dict[str, Any]:
    """Parse tool arguments JSON and mask PII without crashing on malformed strings."""
    stripped = raw_arguments.strip()
    if not stripped:
        return {}
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return {"_raw": mask_pii_text(stripped)}

    if isinstance(parsed, dict):
        return mask_pii_in_data(parsed)
    return {"_raw": mask_pii_in_data(parsed)}


def _derive_tool_verdict(tool_name: str, ok: bool, output: dict[str, Any]) -> str | None:
    if not ok:
        return "ERROR"
    if "verdict" in output and output["verdict"] is not None:
        return str(output["verdict"])
    if tool_name == "search_policy":
        passed = output.get("passed_refusal_gate")
        return "PASSED_REFUSAL_GATE" if passed else "REFUSAL_GATE_TRIGGERED"
    if tool_name == "get_order_status":
        return "FOUND" if output.get("found") else "NOT_FOUND"
    if tool_name == "get_recent_orders":
        count = output.get("order_count", len(output.get("orders", [])))
        return f"FOUND_{count}_ORDERS"
    if tool_name == "escalate_to_human":
        if output.get("created"):
            return f"ESCALATED_{str(output.get('priority', 'normal')).upper()}"
        return "ESCALATION_FAILED"
    return "OK"


def _mask_trace_dict(node: Any) -> Any:
    """Recursively scrub PII from a trace dict while preserving structural IDs."""
    if isinstance(node, str):
        return mask_pii_text(node)
    if isinstance(node, list):
        return [_mask_trace_dict(item) for item in node]
    if isinstance(node, dict):
        masked: dict[str, Any] = {}
        for key, value in node.items():
            if key in _NON_PII_STRUCTURAL_KEYS:
                masked[key] = value
            else:
                masked[key] = _mask_trace_dict(value)
        return masked
    return node


def sanitize_trace(trace: ExecutionTrace) -> ExecutionTrace:
    """Return a validated copy of ExecutionTrace with all PII scrubbed recursively."""
    raw_dict = trace.model_dump(mode="json")
    sanitized_dict = _mask_trace_dict(raw_dict)
    return ExecutionTrace.model_validate(sanitized_dict)


def _append_unique(items: list[str], value: str) -> None:
    if value not in items:
        items.append(value)


def build_execution_trace(
    *,
    trace_id: str,
    session_id: str,
    customer_id: str,
    user_message: str,
    assistant_reply: str,
    intent: IntentName,
    intent_confidence: float,
    route_tier: RouteTier,
    model_used: str,
    safety_flags: Sequence[str],
    tool_traces: Sequence[Any],
    citations: Sequence[str],
    refusal_gate_triggered: bool,
    terminated_by_max_steps: bool,
    validation_retries_used: int,
    steps_taken: int,
    stage_latencies_ms: StageLatenciesMs,
    token_usage: Any,
) -> ExecutionTrace:
    """Assemble a PII-masked ExecutionTrace from an orchestrator turn's telemetry."""
    retrieved_chunks: list[RetrievedChunkTrace] = []
    tools_called: list[ToolCallTrace] = []
    guardrail_outcomes: list[str] = []

    for flag in safety_flags:
        _append_unique(guardrail_outcomes, f"SAFETY_FLAG:{flag}")

    saw_policy_pass = False

    for entry in tool_traces:
        tool_name = str(entry.tool_name)
        ok = bool(entry.ok)
        validation_error = bool(entry.validation_error)
        output = dict(entry.output or {})

        status: Literal["ok", "validation_error", "execution_error"]
        if ok:
            status = "ok"
        elif validation_error:
            status = "validation_error"
            _append_unique(guardrail_outcomes, f"TOOL_VALIDATION_ERROR:{tool_name}")
        else:
            status = "execution_error"
            _append_unique(guardrail_outcomes, f"TOOL_EXECUTION_ERROR:{tool_name}")

        verdict = _derive_tool_verdict(tool_name, ok, output)
        tools_called.append(
            ToolCallTrace(
                step=int(entry.step),
                tool_call_id=str(entry.tool_call_id),
                name=tool_name,
                masked_args=_parse_masked_args(str(entry.raw_arguments)),
                ok=ok,
                status=status,
                verdict=verdict,
                error_message=(
                    mask_pii_text(str(entry.error_message))
                    if entry.error_message
                    else None
                ),
                latency_ms=float(entry.latency_ms),
            )
        )

        if tool_name == "search_policy" and ok:
            passed_gate = bool(output.get("passed_refusal_gate", False))
            if passed_gate:
                saw_policy_pass = True
            for chunk in output.get("results", []):
                if not isinstance(chunk, dict):
                    continue
                retrieved_chunks.append(
                    RetrievedChunkTrace(
                        section_id=str(chunk.get("section_id", "")),
                        section_title=str(chunk.get("section_title", "")),
                        snippet=_truncate_snippet(str(chunk.get("content", ""))),
                        rrf_score=(
                            float(chunk["rrf_score"])
                            if chunk.get("rrf_score") is not None
                            else None
                        ),
                        rerank_score=(
                            float(chunk["rerank_score"])
                            if chunk.get("rerank_score") is not None
                            else None
                        ),
                        passed_refusal_gate=passed_gate,
                    )
                )

        if ok and tool_name == "get_order_status" and output.get("found") is False:
            _append_unique(guardrail_outcomes, "OWNERSHIP_OR_ORDER_NOT_FOUND")
        if ok and tool_name in ("check_return_eligibility", "create_refund_request"):
            if output.get("verdict"):
                _append_unique(guardrail_outcomes, f"FIREWALL:{output['verdict']}")
        if ok and tool_name == "escalate_to_human" and output.get("created") is True:
            priority = str(output.get("priority", "normal")).upper()
            _append_unique(guardrail_outcomes, f"ESCALATION_CREATED:{priority}")

    if refusal_gate_triggered:
        _append_unique(guardrail_outcomes, "REFUSAL_GATE_TRIGGERED")
    elif saw_policy_pass:
        _append_unique(guardrail_outcomes, "REFUSAL_GATE_PASSED")

    if validation_retries_used > 0:
        _append_unique(guardrail_outcomes, f"VALIDATION_RETRIES_USED:{validation_retries_used}")
    if terminated_by_max_steps:
        _append_unique(guardrail_outcomes, "MAX_STEPS_TERMINATED")

    trace = ExecutionTrace(
        trace_id=trace_id,
        session_id=session_id,
        customer_id=customer_id,
        user_message_masked=mask_pii_text(user_message),
        assistant_reply_masked=mask_pii_text(assistant_reply),
        intent=intent,
        intent_confidence=intent_confidence,
        route_tier=route_tier,
        model_used=model_used,
        safety_flags=list(safety_flags),
        retrieved_chunks=retrieved_chunks,
        tools_called=tools_called,
        guardrail_outcomes=guardrail_outcomes,
        citations=list(citations),
        refusal_gate_triggered=refusal_gate_triggered,
        steps_taken=steps_taken,
        stage_latencies_ms=stage_latencies_ms,
        token_usage=TokenUsage(
            prompt_tokens=int(getattr(token_usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(token_usage, "completion_tokens", 0) or 0),
            total_tokens=int(getattr(token_usage, "total_tokens", 0) or 0),
        ),
    )
    return sanitize_trace(trace)


def save_audit_trace(
    trace: ExecutionTrace,
    *,
    database_url: str | None = None,
) -> ExecutionTrace:
    """Persist a recursively PII-masked ExecutionTrace into Postgres audit_logs."""
    clean_trace = sanitize_trace(trace)
    payload_dict = clean_trace.model_dump(mode="json")
    total_latency_int = max(0, int(round(clean_trace.stage_latencies_ms.total)))

    with get_transaction(database_url) as conn:
        with conn.cursor() as cur:
            fk_session_id: str | None = None
            if clean_trace.session_id:
                cur.execute(
                    """
                    SELECT 1
                    FROM chat_sessions
                    WHERE session_id = %s AND customer_id = %s;
                    """,
                    (clean_trace.session_id, clean_trace.customer_id),
                )
                if cur.fetchone() is not None:
                    fk_session_id = clean_trace.session_id

            cur.execute(
                """
                INSERT INTO audit_logs (
                    trace_id,
                    session_id,
                    customer_id,
                    intent,
                    model_used,
                    total_latency_ms,
                    trace_payload,
                    created_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (trace_id) DO UPDATE SET
                    session_id = EXCLUDED.session_id,
                    trace_payload = EXCLUDED.trace_payload,
                    total_latency_ms = EXCLUDED.total_latency_ms
                """,
                (
                    clean_trace.trace_id,
                    fk_session_id,
                    clean_trace.customer_id,
                    clean_trace.intent,
                    clean_trace.model_used,
                    total_latency_int,
                    Jsonb(payload_dict),
                    clean_trace.created_at,
                ),
            )

    return clean_trace


def get_audit_trace(
    trace_id: str,
    *,
    database_url: str | None = None,
) -> AuditLogRecord | None:
    """Fetch a stored ExecutionTrace from Postgres audit_logs by trace_id."""
    clean_id = trace_id.strip()
    if not clean_id:
        return None

    with get_connection(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT trace_id, session_id, customer_id, trace_payload, created_at
                FROM audit_logs
                WHERE trace_id = %s;
                """,
                (clean_id,),
            )
            row = cur.fetchone()

    if row is None:
        return None

    raw_payload = row[3]
    if isinstance(raw_payload, str):
        raw_payload = json.loads(raw_payload)

    return AuditLogRecord(
        trace_id=str(row[0]),
        session_id=str(row[1]) if row[1] is not None else None,
        customer_id=str(row[2]),
        created_at=row[4],
        trace=ExecutionTrace.model_validate(raw_payload),
    )


def delete_audit_trace(
    trace_id: str,
    *,
    database_url: str | None = None,
) -> bool:
    """Delete an audit_logs row by trace_id (used in tests for clean teardown)."""
    clean_id = trace_id.strip()
    if not clean_id:
        return False

    with get_transaction(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM audit_logs WHERE trace_id = %s;", (clean_id,))
            return cur.rowcount > 0
