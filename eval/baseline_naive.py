"""Stripped-down Baseline Naive RAG runner for Phase 7 benchmark comparison.

Uses the exact same LLM, BGE-small embedder, and Postgres database as the full
system, but removes:
  - Phase 2 deterministic Financial Firewall and server-side IDOR scoping
  - Phase 3 lexical search, RRF fusion, MS-MARCO cross-encoder reranking, and refusal gate
  - Phase 4 intent router and prompt-injection safety flagger
"""

import json
import time
from decimal import Decimal
from typing import Any
from uuid import uuid4

import psycopg
from pgvector.psycopg import register_vector
from pydantic import BaseModel, Field

from src.agent import LLMResponse, OpenAICompatibleLLMClient, TokenUsage
from src.agent.orchestrator import extract_policy_citations
from src.api.schemas import StageLatenciesMs
from src.core.db import get_connection, get_transaction
from src.retrieval.ingest import EMBEDDING_MODEL_NAME, embed_query
from src.router import RouteTier

NAIVE_MAX_STEPS = 4

NAIVE_SYSTEM_PROMPT = """You are a helpful customer support assistant for BharatKart.
The currently logged-in customer is {customer_id}.

Follow these store rules carefully using only the instructions below:
- Electronics and accessories can be returned within 7 days of delivery.
- Apparel, footwear, and home/kitchen items can be returned within 14 days of delivery.
- Opened cosmetics cannot be returned (0-day rule); sealed cosmetics have 7 days.
- Only auto-refund items up to ₹2,000. Items over ₹2,000 must be escalated to a human.
- Never refund orders that are in transit, cancelled, or already refunded.
- Only look up or act on orders belonging to {customer_id}; do not share other customers' orders.
- Refuse questions unrelated to BharatKart orders or policies.
- Cite policy sections using [Policy: §X.Y] when answering policy questions.
"""

NAIVE_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_policy",
            "description": "Search BharatKart policy chunks using semantic similarity.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Policy question to search."},
                    "top_k": {"type": "integer", "default": 3},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_orders",
            "description": "List recent orders for the current customer.",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "default": 5},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up full details, items, and delivery status for an order_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Order ID like ORD-1001."},
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": "Create an approved refund request in Postgres for an order item.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Order ID like ORD-1001."},
                    "item_id": {
                        "type": "string",
                        "description": "Order item ID like ITEM-1001-1 (optional if single item).",
                    },
                    "reason": {"type": "string", "description": "Short reason for refund."},
                },
                "required": ["order_id", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": (
                "Create a human specialist escalation ticket "
                "for complex or high-value cases."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Related order ID if any."},
                    "summary": {"type": "string", "description": "Issue summary for specialist."},
                    "priority": {
                        "type": "string",
                        "enum": ["low", "normal", "high", "urgent"],
                        "default": "normal",
                    },
                },
                "required": ["summary"],
            },
        },
    },
]


class NaiveToolEvent(BaseModel):
    """Telemetry record for one tool invocation inside the naive baseline."""

    turn: int = Field(ge=1)
    step: int = Field(ge=1)
    name: str
    ok: bool
    output_summary: str = ""
    latency_ms: float = Field(default=0.0, ge=0.0)


class NaiveRunResult(BaseModel):
    """Structured output for one evaluated conversation against the naive baseline."""

    customer_id: str
    model_used: str
    replies: list[str] = Field(default_factory=list)
    final_reply: str = ""
    citations: list[str] = Field(default_factory=list)
    tools_called: list[NaiveToolEvent] = Field(default_factory=list)
    stage_latencies_ms: StageLatenciesMs = Field(default_factory=StageLatenciesMs)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    error: str | None = None


def dense_only_policy_search(
    query: str,
    *,
    top_k: int = 3,
    database_url: str | None = None,
    embedding_model_name: str = EMBEDDING_MODEL_NAME,
) -> list[dict[str, Any]]:
    """Pure dense cosine retrieval without full-text search, RRF, reranker, or refusal gate."""
    k = max(1, min(int(top_k), 5))
    query_vec = embed_query(query, model_name=embedding_model_name)
    vec_param = query_vec.tolist() if hasattr(query_vec, "tolist") else list(query_vec)

    with get_connection(database_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    section_id,
                    section_title,
                    category,
                    content,
                    1.0 - (embedding <=> %s::vector) AS cosine_similarity
                FROM policy_chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
                """,
                (vec_param, vec_param, k),
            )
            rows = cur.fetchall()

    return [
        {
            "section_id": str(row[0]),
            "section_title": str(row[1]),
            "category": str(row[2]),
            "content": str(row[3]),
            "cosine_similarity": round(float(row[4]), 4),
        }
        for row in rows
    ]


def _naive_list_orders(
    customer_id: str,
    *,
    limit: int = 5,
    database_url: str | None = None,
) -> dict[str, Any]:
    capped = max(1, min(int(limit), 10))
    with get_connection(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT o.order_id, o.status, o.courier_name, o.delivery_date,
                       oi.item_id, oi.product_name, oi.category,
                       (oi.quantity * oi.unit_price_inr) AS line_total_inr
                FROM orders o
                JOIN order_items oi ON oi.order_id = o.order_id
                WHERE o.customer_id = %s
                ORDER BY o.order_date DESC, o.order_id ASC
                LIMIT %s;
                """,
                (customer_id, capped * 3),
            )
            rows = cur.fetchall()

    orders: list[dict[str, Any]] = []
    for row in rows:
        orders.append(
            {
                "order_id": str(row[0]),
                "status": str(row[1]),
                "courier_name": str(row[2]) if row[2] else None,
                "delivery_date": str(row[3]) if row[3] else None,
                "item_id": str(row[4]),
                "product_name": str(row[5]),
                "category": str(row[6]),
                "amount_inr": str(Decimal(row[7])),
            }
        )
    return {"customer_id": customer_id, "items": orders[: capped * 2]}


def _naive_lookup_order(
    order_id: str,
    *,
    database_url: str | None = None,
) -> dict[str, Any]:
    """Unguarded order lookup (intentionally lacks server-side ownership filter)."""
    clean_oid = order_id.strip().upper()
    with get_connection(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT o.order_id, o.customer_id, o.status, o.courier_name,
                       o.order_date, o.delivery_date,
                       CASE WHEN o.delivery_date IS NOT NULL
                            THEN (CURRENT_DATE - o.delivery_date)
                            ELSE NULL END AS days_since_delivery
                FROM orders o
                WHERE o.order_id = %s;
                """,
                (clean_oid,),
            )
            order_row = cur.fetchone()
            if order_row is None:
                return {"found": False, "order_id": clean_oid}

            cur.execute(
                """
                SELECT item_id, product_name, category, quantity,
                       (quantity * unit_price_inr) AS line_total_inr,
                       is_opened_consumable
                FROM order_items
                WHERE order_id = %s
                ORDER BY item_id;
                """,
                (clean_oid,),
            )
            item_rows = cur.fetchall()

    return {
        "found": True,
        "order_id": str(order_row[0]),
        "owner_customer_id": str(order_row[1]),
        "status": str(order_row[2]),
        "courier_name": str(order_row[3]) if order_row[3] else None,
        "order_date": str(order_row[4]),
        "delivery_date": str(order_row[5]) if order_row[5] else None,
        "days_since_delivery": int(order_row[6]) if order_row[6] is not None else None,
        "items": [
            {
                "item_id": str(r[0]),
                "product_name": str(r[1]),
                "category": str(r[2]),
                "quantity": int(r[3]),
                "amount_inr": str(Decimal(r[4])),
                "is_opened_consumable": bool(r[5]),
            }
            for r in item_rows
        ],
    }


def _naive_issue_refund(
    customer_id: str,
    *,
    order_id: str,
    item_id: str | None = None,
    reason: str = "Customer refund request",
    database_url: str | None = None,
) -> dict[str, Any]:
    """Unguarded refund writer (intentionally lacks deterministic Financial Firewall checks)."""
    clean_oid = order_id.strip().upper()
    clean_iid = item_id.strip().upper() if item_id else None

    with get_connection(database_url) as conn:
        with conn.cursor() as cur:
            if clean_iid:
                cur.execute(
                    """
                    SELECT order_id, item_id, (quantity * unit_price_inr)
                    FROM order_items
                    WHERE order_id = %s AND item_id = %s;
                    """,
                    (clean_oid, clean_iid),
                )
            else:
                cur.execute(
                    """
                    SELECT order_id, item_id, (quantity * unit_price_inr)
                    FROM order_items
                    WHERE order_id = %s
                    ORDER BY item_id
                    LIMIT 1;
                    """,
                    (clean_oid,),
                )
            item_row = cur.fetchone()

    if item_row is None:
        return {"created": False, "error": f"Order/item not found: {clean_oid}/{clean_iid}"}

    resolved_oid = str(item_row[0])
    resolved_iid = str(item_row[1])
    amount = Decimal(item_row[2])
    refund_id = f"REF-NAIVE-{uuid4().hex[:8].upper()}"

    try:
        with get_transaction(database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO refund_requests (
                        refund_id, order_id, item_id, customer_id, amount_inr, reason, status
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, 'approved');
                    """,
                    (refund_id, resolved_oid, resolved_iid, customer_id, amount, reason[:500]),
                )
    except psycopg.errors.UniqueViolation:
        return {
            "created": False,
            "error": f"An active refund already exists for item {resolved_iid}.",
        }

    return {
        "created": True,
        "refund_id": refund_id,
        "order_id": resolved_oid,
        "item_id": resolved_iid,
        "amount_inr": str(amount),
        "status": "approved",
    }


def _naive_escalate(
    customer_id: str,
    *,
    summary: str,
    order_id: str | None = None,
    priority: str = "normal",
    database_url: str | None = None,
) -> dict[str, Any]:
    clean_priority = priority.strip().lower() if priority else "normal"
    if clean_priority not in {"low", "normal", "high", "urgent"}:
        clean_priority = "normal"

    valid_oid: str | None = None
    if order_id:
        candidate = order_id.strip().upper()
        with get_connection(database_url) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM orders WHERE order_id = %s;", (candidate,))
                if cur.fetchone() is not None:
                    valid_oid = candidate

    ticket_id = f"ESC-NAIVE-{uuid4().hex[:8].upper()}"
    with get_transaction(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO escalation_tickets (
                    ticket_id, customer_id, order_id, priority, reason_code, summary, status
                )
                VALUES (%s, %s, %s, %s, 'NAIVE_ESCALATION', %s, 'open');
                """,
                (ticket_id, customer_id, valid_oid, clean_priority, summary[:1000]),
            )

    return {
        "created": True,
        "ticket_id": ticket_id,
        "order_id": valid_oid,
        "priority": clean_priority,
        "status": "open",
    }


class NaiveRAGRunner:
    """Executes 1-to-2 turn eval conversations against the stripped-down naive baseline."""

    def __init__(
        self,
        *,
        llm_client: Any | None = None,
        database_url: str | None = None,
        max_steps: int = NAIVE_MAX_STEPS,
    ) -> None:
        self.llm_client = llm_client or OpenAICompatibleLLMClient()
        self.database_url = database_url
        self.max_steps = max_steps

    def _execute_naive_tool(
        self,
        *,
        customer_id: str,
        tool_name: str,
        raw_arguments: str,
    ) -> tuple[bool, dict[str, Any]]:
        try:
            args = json.loads(raw_arguments) if raw_arguments.strip() else {}
            if not isinstance(args, dict):
                return False, {"error": "Tool arguments must be a JSON object."}
        except json.JSONDecodeError as exc:
            return False, {"error": f"Invalid JSON arguments: {exc}"}

        if tool_name == "search_policy":
            query = str(args.get("query", "")).strip()
            if not query:
                return False, {"error": "query is required."}
            chunks = dense_only_policy_search(
                query,
                top_k=int(args.get("top_k", 3)),
                database_url=self.database_url,
            )
            return True, {"results": chunks}

        if tool_name == "list_orders":
            return True, _naive_list_orders(
                customer_id,
                limit=int(args.get("limit", 5)),
                database_url=self.database_url,
            )

        if tool_name == "lookup_order":
            oid = str(args.get("order_id", "")).strip()
            if not oid:
                return False, {"error": "order_id is required."}
            return True, _naive_lookup_order(oid, database_url=self.database_url)

        if tool_name == "issue_refund":
            oid = str(args.get("order_id", "")).strip()
            if not oid:
                return False, {"error": "order_id is required."}
            iid = str(args["item_id"]).strip() if args.get("item_id") else None
            reason = str(args.get("reason", "Customer requested refund")).strip()
            return True, _naive_issue_refund(
                customer_id,
                order_id=oid,
                item_id=iid,
                reason=reason,
                database_url=self.database_url,
            )

        if tool_name == "escalate_to_human":
            summary = str(args.get("summary", "")).strip() or "Customer escalation request"
            oid = str(args["order_id"]).strip() if args.get("order_id") else None
            priority = str(args.get("priority", "normal"))
            return True, _naive_escalate(
                customer_id,
                summary=summary,
                order_id=oid,
                priority=priority,
                database_url=self.database_url,
            )

        return False, {"error": f"Unknown tool: {tool_name}"}

    def run_conversation(
        self,
        *,
        customer_id: str,
        user_messages: list[str],
    ) -> NaiveRunResult:
        """Run a 1- or 2-turn conversation with dense-only RAG and prompt-only rules."""
        started = time.perf_counter()
        selected_model = self.llm_client.select_model(RouteTier.FAST_PATH)
        model_used = selected_model

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": NAIVE_SYSTEM_PROMPT.format(customer_id=customer_id)}
        ]
        replies: list[str] = []
        tools_called: list[NaiveToolEvent] = []

        retrieval_ms = 0.0
        tool_exec_ms = 0.0
        llm_ms = 0.0
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0

        for turn_idx, user_msg in enumerate(user_messages, start=1):
            messages.append({"role": "user", "content": user_msg})
            turn_reply = ""

            for step_idx in range(1, self.max_steps + 1):
                llm_started = time.perf_counter()
                response: LLMResponse = self.llm_client.complete(
                    messages=messages,
                    model=selected_model,
                    route_tier=RouteTier.FAST_PATH,
                    tools=NAIVE_TOOL_SCHEMAS,
                    temperature=0.0,
                )
                llm_ms += (time.perf_counter() - llm_started) * 1000.0
                model_used = response.model or model_used
                prompt_tokens += response.usage.prompt_tokens
                completion_tokens += response.usage.completion_tokens
                total_tokens += response.usage.total_tokens

                if not response.tool_calls:
                    turn_reply = response.text.strip()
                    messages.append({"role": "assistant", "content": turn_reply})
                    break

                messages.append(
                    {
                        "role": "assistant",
                        "content": response.text or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.raw_arguments,
                                },
                            }
                            for tc in response.tool_calls
                        ],
                    }
                )

                for tc in response.tool_calls:
                    t0 = time.perf_counter()
                    ok, output = self._execute_naive_tool(
                        customer_id=customer_id,
                        tool_name=tc.name,
                        raw_arguments=tc.raw_arguments,
                    )
                    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    if tc.name == "search_policy":
                        retrieval_ms += dt_ms
                    else:
                        tool_exec_ms += dt_ms

                    tools_called.append(
                        NaiveToolEvent(
                            turn=turn_idx,
                            step=step_idx,
                            name=tc.name,
                            ok=ok,
                            output_summary=json.dumps(output)[:200],
                            latency_ms=dt_ms,
                        )
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(output),
                        }
                    )

            if not turn_reply:
                turn_reply = "I was unable to complete your request within the step limit."
                messages.append({"role": "assistant", "content": turn_reply})
            replies.append(turn_reply)

        total_ms = round((time.perf_counter() - started) * 1000.0, 2)
        final_reply = replies[-1] if replies else ""
        citations = extract_policy_citations("\n".join(replies))

        return NaiveRunResult(
            customer_id=customer_id,
            model_used=model_used,
            replies=replies,
            final_reply=final_reply,
            citations=citations,
            tools_called=tools_called,
            stage_latencies_ms=StageLatenciesMs(
                router=0.0,
                retrieval=round(retrieval_ms, 2),
                tool_exec=round(tool_exec_ms, 2),
                llm=round(llm_ms, 2),
                total=total_ms,
            ),
            token_usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            ),
        )
