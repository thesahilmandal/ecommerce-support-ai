import json
from collections.abc import Iterator
from typing import Any
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import APIConnectionError

from src.agent import (
    AgentOrchestrator,
    LLMResponse,
    TokenUsage,
    ToolCallRequest,
    delete_session,
)
from src.api.main import (
    create_app,
    get_ollama_health_checker,
    get_orchestrator,
)
from src.api.schemas import SubsystemHealth
from src.core.audit import delete_audit_trace
from src.core.db import get_connection
from src.router import RouteTier


class _SequenceLLMClient:
    """Deterministic stub LLM returning scripted tool calls and replies for CI tests."""

    fast_model = "test-fast-model"
    complex_model = "test-complex-model"

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)

    def select_model(self, route_tier: RouteTier) -> str:
        return self.complex_model if route_tier == RouteTier.COMPLEX_PATH else self.fast_model

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        if not self._responses:
            raise AssertionError("No scripted LLM responses remaining.")
        return self._responses.pop(0)


class _FailingLLMClient:
    """Stub LLM that simulates an unreachable Ollama backend."""

    fast_model = "test-fast-model"
    complex_model = "test-complex-model"

    def __init__(self, error: Exception) -> None:
        self._error = error

    def select_model(self, route_tier: RouteTier) -> str:
        return self.fast_model

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        raise self._error


def _new_session_id(prefix: str) -> str:
    return f"{prefix}-{uuid4().hex[:10].upper()}"


def _fetch_raw_audit_payload(trace_id: str) -> dict[str, Any] | None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT trace_payload FROM audit_logs WHERE trace_id = %s;",
                (trace_id,),
            )
            row = cur.fetchone()
    if row is None:
        return None
    payload = row[0]
    return json.loads(payload) if isinstance(payload, str) else payload


@pytest.fixture(scope="module")
def api_app() -> Iterator[Any]:
    app = create_app()
    yield app


@pytest.fixture(scope="module")
def client(api_app: Any) -> Iterator[TestClient]:
    with TestClient(api_app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def clear_overrides(api_app: Any) -> Iterator[None]:
    api_app.dependency_overrides.clear()
    yield
    api_app.dependency_overrides.clear()


def test_health_endpoint_reports_healthy_and_degraded_states(
    api_app: Any,
    client: TestClient,
) -> None:
    api_app.dependency_overrides[get_ollama_health_checker] = lambda: (
        lambda: SubsystemHealth(status="healthy", detail="Stub Ollama healthy.")
    )
    resp_ok = client.get("/api/health")
    assert resp_ok.status_code == 200
    body_ok = resp_ok.json()
    assert body_ok["status"] == "healthy"
    assert body_ok["database"]["status"] == "healthy"
    assert body_ok["ml_models"]["status"] == "healthy"
    assert body_ok["ollama"]["status"] == "healthy"

    api_app.dependency_overrides[get_ollama_health_checker] = lambda: (
        lambda: SubsystemHealth(status="unhealthy", detail="Ollama stopped.")
    )
    resp_deg = client.get("/api/health")
    assert resp_deg.status_code == 200
    body_deg = resp_deg.json()
    assert body_deg["status"] == "degraded"
    assert body_deg["database"]["status"] == "healthy"
    assert body_deg["ml_models"]["status"] == "healthy"
    assert body_deg["ollama"]["status"] == "unhealthy"


def test_demo_customers_returns_four_seeded_personas(client: TestClient) -> None:
    resp = client.get("/api/demo/customers")
    assert resp.status_code == 200
    customers = resp.json()["customers"]
    assert [c["customer_id"] for c in customers] == [
        "CUST-1001",
        "CUST-1002",
        "CUST-1003",
        "CUST-1007",
    ]
    labels = " ".join(c["persona_label"].lower() for c in customers)
    assert "priya" in labels
    assert "laptop buyer" in labels
    assert "fraud tester" in labels
    assert "diwali shopper" in labels


@pytest.mark.parametrize(
    "header_value",
    [None, "", "   ", "INVALID", "CUST-9999", "CUST-1001' OR '1'='1"],
)
def test_auth_rejects_missing_or_invalid_customer_headers_with_401(
    client: TestClient,
    header_value: str | None,
) -> None:
    headers = {"X-Customer-ID": header_value} if header_value is not None else {}

    chat_resp = client.post(
        "/api/chat",
        headers=headers,
        json={"session_id": "SESS-UNAUTH", "message": "Track my order"},
    )
    assert chat_resp.status_code == 401

    sess_resp = client.get("/api/sessions/SESS-UNAUTH", headers=headers)
    assert sess_resp.status_code == 401

    trace_resp = client.get("/api/traces/TRC-DOESNOTEXIST", headers=headers)
    assert trace_resp.status_code == 401


def test_chat_persists_pii_masked_audit_trace_and_session_history(
    api_app: Any,
    client: TestClient,
) -> None:
    session_id = _new_session_id("API-PII")
    trace_id = ""
    fake_llm = _SequenceLLMClient(
        [
            LLMResponse(
                model="test-fast-model",
                tool_calls=[
                    ToolCallRequest(
                        id="call_policy_1",
                        name="search_policy",
                        raw_arguments=json.dumps(
                            {
                                "query": "opened cosmetics face wash return policy",
                                "top_k": 3,
                            }
                        ),
                    )
                ],
                usage=TokenUsage(prompt_tokens=110, completion_tokens=20, total_tokens=130),
                latency_ms=4.0,
            ),
            LLMResponse(
                model="test-fast-model",
                text=(
                    "Opened cosmetics cannot be returned under [Policy: §3.4]. "
                    "We checked ORD-1001 for priya.sharma@example.in (+91-9876543210)."
                ),
                usage=TokenUsage(prompt_tokens=210, completion_tokens=35, total_tokens=245),
                latency_ms=5.0,
            ),
        ]
    )
    api_app.dependency_overrides[get_orchestrator] = lambda: AgentOrchestrator(
        llm_client=fake_llm
    )

    try:
        resp = client.post(
            "/api/chat",
            headers={"X-Customer-ID": "CUST-1001"},
            json={
                "session_id": session_id,
                "message": (
                    "Can I return opened face wash from ORD-1001? "
                    "Call +91-9876543210 or email priya.sharma@example.in at "
                    "Flat 4B, 42 MG Road, PIN 560038."
                ),
            },
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        trace_id = data["trace_id"]

        assert data["session_id"] == session_id
        assert "[Policy: §3.4]" in data["reply"]
        assert trace_id.startswith("TRC-")

        trace = data["trace"]
        assert trace["customer_id"] == "CUST-1001"
        assert trace["stage_latencies_ms"]["router"] > 0
        assert trace["stage_latencies_ms"]["retrieval"] > 0
        assert trace["stage_latencies_ms"]["total"] > 0
        assert trace["token_usage"]["total_tokens"] == 375
        assert len(trace["retrieved_chunks"]) >= 1
        assert trace["retrieved_chunks"][0]["rrf_score"] is not None
        assert trace["retrieved_chunks"][0]["rerank_score"] is not None

        # Verify raw JSONB stored in Postgres audit_logs has zero raw PII
        raw_db_payload = _fetch_raw_audit_payload(trace_id)
        assert raw_db_payload is not None
        raw_json = json.dumps(raw_db_payload)
        assert "9876543210" not in raw_json
        assert "priya.sharma@example.in" not in raw_json
        assert "560038" not in raw_json
        assert "[REDACTED_PHONE]" in raw_json
        assert "[REDACTED_EMAIL]" in raw_json
        assert "[REDACTED_ADDRESS]" in raw_json
        assert "ORD-1001" in raw_json

        # Owner can read GET /api/traces/{trace_id}
        trace_resp = client.get(
            f"/api/traces/{trace_id}",
            headers={"X-Customer-ID": "CUST-1001"},
        )
        assert trace_resp.status_code == 200
        assert trace_resp.json()["trace_id"] == trace_id
        assert trace_resp.json()["customer_id"] == "CUST-1001"

        # Owner can read GET /api/sessions/{session_id}
        sess_resp = client.get(
            f"/api/sessions/{session_id}",
            headers={"X-Customer-ID": "CUST-1001"},
        )
        assert sess_resp.status_code == 200
        sess_data = sess_resp.json()
        assert sess_data["message_count"] == 2
        assert [m["role"] for m in sess_data["messages"]] == ["user", "assistant"]
    finally:
        if trace_id:
            delete_audit_trace(trace_id)
        delete_session(session_id, "CUST-1001")


def test_cross_customer_session_and_trace_access_returns_403_and_missing_returns_404(
    api_app: Any,
    client: TestClient,
) -> None:
    session_id = _new_session_id("API-IDOR")
    trace_id = ""
    fake_llm = _SequenceLLMClient(
        [
            LLMResponse(
                model="test-fast-model",
                text="Your order ORD-1002 was delivered.",
                usage=TokenUsage(prompt_tokens=60, completion_tokens=10, total_tokens=70),
                latency_ms=2.0,
            ),
            LLMResponse(
                model="test-fast-model",
                text="Should not execute for foreign customer.",
                usage=TokenUsage(prompt_tokens=60, completion_tokens=10, total_tokens=70),
                latency_ms=2.0,
            ),
        ]
    )
    api_app.dependency_overrides[get_orchestrator] = lambda: AgentOrchestrator(
        llm_client=fake_llm
    )

    try:
        # Customer 1001 creates session + trace
        resp = client.post(
            "/api/chat",
            headers={"X-Customer-ID": "CUST-1001"},
            json={"session_id": session_id, "message": "Where is ORD-1002?"},
        )
        assert resp.status_code == 200
        trace_id = resp.json()["trace_id"]

        # Customer 1002 attempts to read CUST-1001's session -> 403
        foreign_sess = client.get(
            f"/api/sessions/{session_id}",
            headers={"X-Customer-ID": "CUST-1002"},
        )
        assert foreign_sess.status_code == 403

        # Customer 1002 attempts to post into CUST-1001's session -> 403
        foreign_chat = client.post(
            "/api/chat",
            headers={"X-Customer-ID": "CUST-1002"},
            json={"session_id": session_id, "message": "Hijack session"},
        )
        assert foreign_chat.status_code == 403

        # Customer 1002 attempts to read CUST-1001's audit trace -> 403
        foreign_trace = client.get(
            f"/api/traces/{trace_id}",
            headers={"X-Customer-ID": "CUST-1002"},
        )
        assert foreign_trace.status_code == 403

        # Unknown session or trace -> 404
        assert (
            client.get(
                "/api/sessions/SESS-NONEXISTENT-999",
                headers={"X-Customer-ID": "CUST-1001"},
            ).status_code
            == 404
        )
        assert (
            client.get(
                "/api/traces/TRC-NONEXISTENT-999",
                headers={"X-Customer-ID": "CUST-1001"},
            ).status_code
            == 404
        )
    finally:
        if trace_id:
            delete_audit_trace(trace_id)
        delete_session(session_id, "CUST-1001")


@pytest.mark.parametrize(
    "exc",
    [
        APIConnectionError(
            request=httpx.Request("POST", "http://localhost:11434/v1/chat/completions")
        ),
        httpx.ConnectError("Connection refused on port 11434"),
    ],
)
def test_chat_returns_clean_503_when_ollama_is_unreachable(
    api_app: Any,
    client: TestClient,
    exc: Exception,
) -> None:
    session_id = _new_session_id("API-503")
    api_app.dependency_overrides[get_orchestrator] = lambda: AgentOrchestrator(
        llm_client=_FailingLLMClient(exc)
    )

    resp = client.post(
        "/api/chat",
        headers={"X-Customer-ID": "CUST-1001"},
        json={"session_id": session_id, "message": "Where is my order ORD-1001?"},
    )
    assert resp.status_code == 503
    assert "LLM backend unavailable" in resp.json()["detail"]
