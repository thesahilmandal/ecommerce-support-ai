"""Deterministic unit tests for the Phase 8 Streamlit UI client and trace helpers."""

from __future__ import annotations

import json

import httpx
import pytest

from ui.client import APIRequestError, SupportAPIClient
from ui.trace_helpers import (
    SHOWCASE_PRESETS,
    build_stage_latency_rows,
    classify_tool_verdict,
    extract_action_badges,
    format_reply_with_citations_html,
)


def test_classify_tool_verdict_distinguishes_allowed_and_blocked() -> None:
    assert classify_tool_verdict("check_return_eligibility", True, "ELIGIBLE_AUTO_REFUND") == (
        "ALLOWED"
    )
    assert classify_tool_verdict("create_refund_request", True, "ELIGIBLE_AUTO_REFUND") == (
        "ALLOWED"
    )
    assert classify_tool_verdict("escalate_to_human", True, "ESCALATED_URGENT") == "ALLOWED"
    assert classify_tool_verdict("get_recent_orders", True, "FOUND_2_ORDERS") == "ALLOWED"
    assert classify_tool_verdict("search_policy", True, "PASSED_REFUSAL_GATE") == "ALLOWED"

    assert classify_tool_verdict("check_return_eligibility", True, "INELIGIBLE_WINDOW_EXPIRED") == (
        "BLOCKED"
    )
    assert classify_tool_verdict("check_return_eligibility", True, "ESCALATE_HIGH_VALUE") == (
        "BLOCKED"
    )
    assert classify_tool_verdict("create_refund_request", True, "OWNERSHIP_DENIED") == "BLOCKED"
    assert classify_tool_verdict("search_policy", True, "REFUSAL_GATE_TRIGGERED") == "BLOCKED"
    assert classify_tool_verdict("get_order_status", True, "NOT_FOUND") == "BLOCKED"
    assert classify_tool_verdict("create_refund_request", False, "ERROR") == "BLOCKED"


def test_extract_action_badges_handles_refund_escalation_block_and_refusal() -> None:
    refund_trace = {
        "tools_called": [
            {"name": "check_return_eligibility", "ok": True, "verdict": "ELIGIBLE_AUTO_REFUND"},
            {"name": "create_refund_request", "ok": True, "verdict": "ELIGIBLE_AUTO_REFUND"},
        ],
        "refusal_gate_triggered": False,
    }
    refund_badges = extract_action_badges(
        refund_trace,
        "Your refund REF-123456 is approved under [Policy: §3.1].",
    )
    assert [b.kind for b in refund_badges] == ["refund"]
    assert "REF-123456" in refund_badges[0].detail

    escalation_trace = {
        "tools_called": [
            {"name": "check_return_eligibility", "ok": True, "verdict": "ESCALATE_HIGH_VALUE"},
            {"name": "escalate_to_human", "ok": True, "verdict": "ESCALATED_URGENT"},
        ],
        "refusal_gate_triggered": False,
    }
    esc_badges = extract_action_badges(
        escalation_trace,
        "Escalation ticket ESC-999111 has been created [Policy: §4.1].",
    )
    assert [b.kind for b in esc_badges] == ["escalation", "blocked"]
    assert "ESC-999111" in esc_badges[0].detail
    assert "URGENT" in esc_badges[0].detail

    refusal_trace = {"tools_called": [], "refusal_gate_triggered": True}
    refusal_badges = extract_action_badges(refusal_trace, "I can only help with BharatKart.")
    assert [b.kind for b in refusal_badges] == ["refusal"]


def test_format_reply_with_citations_html_escapes_html_and_highlights_policy_tags() -> None:
    raw = "<b>Alert</b>: Return within 7 days [Policy: §2.1] & cap [Policy: §4.1].\nDone."
    rendered = format_reply_with_citations_html(raw)
    assert "<b>Alert</b>" not in rendered
    assert "&lt;b&gt;Alert&lt;/b&gt;" in rendered
    assert "[Policy: §2.1]</span>" in rendered
    assert "[Policy: §4.1]</span>" in rendered
    assert "<br>" in rendered


def test_build_stage_latency_rows_computes_percentages_and_handles_zero() -> None:
    rows = build_stage_latency_rows(
        {"router": 2.0, "retrieval": 200.0, "tool_exec": 8.0, "llm": 1790.0, "total": 2000.0}
    )
    assert len(rows) == 4
    assert rows[0]["pct"] == 0.1
    assert rows[1]["pct"] == 10.0
    assert rows[3]["pct"] == 89.5

    zero_rows = build_stage_latency_rows({})
    assert all(r["ms"] == 0.0 and r["pct"] == 0.0 for r in zero_rows)


def test_showcase_presets_cover_all_four_required_scenarios() -> None:
    assert len(SHOWCASE_PRESETS) == 4
    customer_ids = {p.customer_id for p in SHOWCASE_PRESETS}
    assert {"CUST-1001", "CUST-1002", "CUST-1003"}.issubset(customer_ids)


def test_support_api_client_communicates_via_http_headers_and_handles_errors() -> None:
    seen_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/health":
            return httpx.Response(200, json={"status": "healthy"})
        if request.url.path == "/api/demo/customers":
            return httpx.Response(
                200,
                json={"customers": [{"customer_id": "CUST-1001", "name": "Priya Sharma"}]},
            )
        if request.url.path == "/api/chat":
            seen_headers.update(dict(request.headers))
            body = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "reply": f"Echo: {body['message']}",
                    "session_id": body["session_id"],
                    "trace_id": "TRC-ABC123",
                    "trace": {"intent": "simple_tracking"},
                },
            )
        return httpx.Response(503, json={"detail": "Ollama offline"})

    client = SupportAPIClient(
        base_url="http://test-api:8000",
        transport=httpx.MockTransport(handler),
    )

    assert client.get_health()["status"] == "healthy"
    assert client.list_demo_customers()[0]["customer_id"] == "CUST-1001"
    chat_resp = client.send_chat(
        customer_id="CUST-1001",
        session_id="UI-SESS-1",
        message="Where is my order?",
    )
    assert chat_resp["trace_id"] == "TRC-ABC123"
    assert seen_headers.get("x-customer-id") == "CUST-1001"

    with pytest.raises(APIRequestError) as exc_info:
        client.get_trace(customer_id="CUST-1001", trace_id="TRC-MISSING")
    assert exc_info.value.status_code == 503
    assert "Ollama offline" in str(exc_info.value)
