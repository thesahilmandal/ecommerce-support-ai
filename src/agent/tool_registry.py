import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.retrieval.search import PolicySearchResult, search_policies
from src.tools import (
    check_return_eligibility,
    create_refund_request,
    escalate_to_human,
    get_order_status,
    get_recent_orders,
)


class _StrictToolArgs(BaseModel):
    """Base schema for LLM tool arguments: forbid extra keys such as customer_id."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class GetOrderStatusArgs(_StrictToolArgs):
    order_id: str = Field(
        min_length=1,
        description="Order identifier to look up, for example 'ORD-1002'.",
    )


class GetRecentOrdersArgs(_StrictToolArgs):
    limit: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of recent orders to return (use default 5 so orders are not missed).",
    )


class CheckReturnEligibilityArgs(_StrictToolArgs):
    order_id: str = Field(
        min_length=1,
        description="Order identifier containing the item, for example 'ORD-1001'.",
    )
    item_id: str = Field(
        min_length=1,
        description="Specific line-item identifier from the order, for example 'ITEM-1001-1'.",
    )
    reason: str = Field(
        min_length=1,
        description="Customer's stated reason for returning or disputing the item.",
    )


class CreateRefundRequestArgs(_StrictToolArgs):
    order_id: str = Field(
        min_length=1,
        description="Order identifier containing the item, for example 'ORD-1001'.",
    )
    item_id: str = Field(
        min_length=1,
        description="Specific line-item identifier to refund, for example 'ITEM-1001-1'.",
    )
    reason: str = Field(
        min_length=1,
        description="Verified defect or return reason for the refund request.",
    )


class EscalateToHumanArgs(_StrictToolArgs):
    order_id: str | None = Field(
        default=None,
        description="Optional order identifier related to the escalation, for example 'ORD-1003'.",
    )
    reason_code: str = Field(
        min_length=1,
        description=(
            "Structured escalation code such as 'ESCALATE_HIGH_VALUE', "
            "'DAMAGED_ITEM_REVIEW', 'COURIER_THEFT_INVESTIGATION', or 'CUSTOMER_REQUESTED_HUMAN'."
        ),
    )
    summary: str = Field(
        min_length=1,
        description="Concise factual summary of the customer's issue and order/item details.",
    )
    policy_reference: str | None = Field(
        default=None,
        description="Optional policy section reference, for example '§4.1' or '§4.3'.",
    )

    @field_validator("order_id", "policy_reference", mode="before")
    @classmethod
    def _blank_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value


class SearchPolicyArgs(_StrictToolArgs):
    query: str = Field(
        min_length=1,
        description=(
            "Natural-language question about BharatKart store policies, return windows, "
            "refund timelines, auto-refund caps, shipping fees, or escalations."
        ),
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Number of top policy chunks to retrieve (1 to 5, default 3).",
    )


class ToolExecutionOutcome(BaseModel):
    """Structured result of validating and running one LLM-requested tool call."""

    tool_call_id: str
    tool_name: str
    ok: bool
    validation_error: bool = False
    error_message: str | None = None
    output: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = Field(default=0.0, ge=0.0)

    def to_tool_message(self) -> dict[str, str]:
        """Format this tool outcome as an OpenAI-compatible role='tool' message."""
        if self.ok:
            payload: dict[str, Any] = self.output
        else:
            payload = {
                "ok": False,
                "error_type": "validation_error" if self.validation_error else "execution_error",
                "error": self.error_message or "Tool execution failed.",
            }
        return {
            "role": "tool",
            "tool_call_id": self.tool_call_id,
            "name": self.tool_name,
            "content": json.dumps(payload, ensure_ascii=False, default=str),
        }


@dataclass(frozen=True)
class _ToolSpec:
    name: str
    description: str
    args_model: type[_StrictToolArgs]
    handler: Callable[[_StrictToolArgs, str, str | None], dict[str, Any]]


def _strip_schema_titles(node: Any) -> Any:
    """Remove redundant Pydantic 'title' metadata to keep LLM tool prompts compact."""
    if isinstance(node, dict):
        return {
            key: _strip_schema_titles(val)
            for key, val in node.items()
            if key != "title"
        }
    if isinstance(node, list):
        return [_strip_schema_titles(item) for item in node]
    return node


def _format_validation_error(tool_name: str, exc: ValidationError) -> str:
    details = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ())) or "arguments"
        msg = err.get("msg", "Invalid value")
        details.append(f"{loc}: {msg}")
    return f"Invalid arguments for tool '{tool_name}': " + "; ".join(details)


def _strip_sku_from_items(items: Any) -> Any:
    """Omit unused SKU codes from LLM tool observations so small models use item_id."""
    if not isinstance(items, list):
        return items
    return [
        {k: v for k, v in item.items() if k != "sku"} if isinstance(item, dict) else item
        for item in items
    ]


def _eligibility_next_action(payload: dict[str, Any]) -> str:
    """Provide an explicit next-step directive derived deterministically from verdict."""
    verdict = str(payload.get("verdict") or "")
    order_id = str(payload.get("order_id") or "")
    item_id = str(payload.get("item_id") or "")

    if verdict == "ELIGIBLE_AUTO_REFUND":
        return (
            "Eligible for automatic refund. If the customer requested or confirmed the refund, "
            f"call create_refund_request now with order_id='{order_id}', "
            f"item_id='{item_id}', and the return/defect reason before replying."
        )
    if verdict == "ESCALATE_HIGH_VALUE":
        return (
            "Auto-refund is blocked above ₹2,000 [Policy: §4.1]. Do NOT call "
            "create_refund_request. Call escalate_to_human now with "
            f"order_id='{order_id}', reason_code='ESCALATE_HIGH_VALUE', "
            "a concise summary, and policy_reference='§4.1' before replying."
        )
    return (
        "Not eligible for automatic refund. Do NOT call create_refund_request. "
        "Explain reason_detail clearly and cite the applicable [Policy: §X.Y] section."
    )


def _serialize_policy_search(result: PolicySearchResult) -> dict[str, Any]:
    return {
        "query": result.query,
        "passed_refusal_gate": result.passed_refusal_gate,
        "top_rerank_score": result.top_rerank_score,
        "refusal_threshold": result.refusal_threshold,
        "results": [
            {
                "section_id": chunk.section_id,
                "section_title": chunk.section_title,
                "category": chunk.category,
                "content": chunk.content,
                "rrf_score": chunk.rrf_score,
                "rerank_score": chunk.rerank_score,
            }
            for chunk in result.results
        ],
    }


class ToolRegistry:
    """Registry exposing strict OpenAI tool schemas with server-side customer_id injection."""

    def __init__(
        self,
        *,
        database_url: str | None = None,
        policy_search_fn: Callable[..., PolicySearchResult] = search_policies,
    ) -> None:
        self._database_url = database_url
        self._policy_search_fn = policy_search_fn
        self._tools: dict[str, _ToolSpec] = {
            "get_order_status": _ToolSpec(
                name="get_order_status",
                description=(
                    "Fetch live status, delivery dates, and line items (with item_id) "
                    "when order_id is already known."
                ),
                args_model=GetOrderStatusArgs,
                handler=self._run_get_order_status,
            ),
            "get_recent_orders": _ToolSpec(
                name="get_recent_orders",
                description=(
                    "List recent orders and line items (default limit=5). "
                    "ONLY use when no order_id is provided."
                ),
                args_model=GetRecentOrdersArgs,
                handler=self._run_get_recent_orders,
            ),
            "check_return_eligibility": _ToolSpec(
                name="check_return_eligibility",
                description=(
                    "Check return/refund eligibility directly when order_id and item_id are "
                    "known. Call this BEFORE create_refund_request or escalate_to_human."
                ),
                args_model=CheckReturnEligibilityArgs,
                handler=self._run_check_return_eligibility,
            ),
            "create_refund_request": _ToolSpec(
                name="create_refund_request",
                description=(
                    "Create an auto-refund in Postgres immediately after "
                    "check_return_eligibility returns verdict='ELIGIBLE_AUTO_REFUND'."
                ),
                args_model=CreateRefundRequestArgs,
                handler=self._run_create_refund_request,
            ),
            "escalate_to_human": _ToolSpec(
                name="escalate_to_human",
                description=(
                    "Create a human escalation ticket immediately after "
                    "check_return_eligibility returns verdict='ESCALATE_HIGH_VALUE'."
                ),
                args_model=EscalateToHumanArgs,
                handler=self._run_escalate_to_human,
            ),
            "search_policy": _ToolSpec(
                name="search_policy",
                description=(
                    "Search official BharatKart support policies and return/refund rules. "
                    "Returns citable sections ([Policy: §X.Y]) and refusal-gate status."
                ),
                args_model=SearchPolicyArgs,
                handler=self._run_search_policy,
            ),
        }

    @property
    def tool_names(self) -> tuple[str, ...]:
        return tuple(self._tools.keys())

    def get_openai_schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI-compatible function schemas with zero customer_id parameters exposed."""
        schemas: list[dict[str, Any]] = []
        for spec in self._tools.values():
            params = _strip_schema_titles(spec.args_model.model_json_schema())
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": params,
                    },
                }
            )
        return schemas

    def execute_tool_call(
        self,
        *,
        tool_call_id: str,
        tool_name: str,
        raw_arguments: str,
        authenticated_customer_id: str,
    ) -> ToolExecutionOutcome:
        """Validate JSON tool arguments with Pydantic and inject server customer_id."""
        started = time.perf_counter()
        spec = self._tools.get(tool_name)
        if spec is None:
            valid_names = ", ".join(self.tool_names)
            return ToolExecutionOutcome(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                ok=False,
                validation_error=True,
                error_message=f"Unknown tool '{tool_name}'. Available tools: {valid_names}.",
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )

        try:
            parsed = json.loads(raw_arguments) if raw_arguments.strip() else {}
        except json.JSONDecodeError as exc:
            return ToolExecutionOutcome(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                ok=False,
                validation_error=True,
                error_message=(
                    f"Malformed JSON arguments for tool '{tool_name}': {exc.msg}. "
                    "Respond with a valid JSON object matching the schema."
                ),
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )

        if not isinstance(parsed, dict):
            return ToolExecutionOutcome(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                ok=False,
                validation_error=True,
                error_message=(
                    f"Arguments for tool '{tool_name}' must be a JSON object, "
                    f"got {type(parsed).__name__}."
                ),
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )

        try:
            validated_args = spec.args_model.model_validate(parsed)
        except ValidationError as exc:
            return ToolExecutionOutcome(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                ok=False,
                validation_error=True,
                error_message=_format_validation_error(tool_name, exc),
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )

        try:
            output = spec.handler(validated_args, authenticated_customer_id, self._database_url)
        except Exception as exc:
            return ToolExecutionOutcome(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                ok=False,
                validation_error=False,
                error_message=f"Tool '{tool_name}' failed: {exc}",
                latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
            )

        return ToolExecutionOutcome(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            ok=True,
            output=output,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 2),
        )

    def _run_get_order_status(
        self,
        args: _StrictToolArgs,
        authenticated_customer_id: str,
        database_url: str | None,
    ) -> dict[str, Any]:
        assert isinstance(args, GetOrderStatusArgs)
        res = get_order_status(
            authenticated_customer_id=authenticated_customer_id,
            order_id=args.order_id,
            database_url=database_url,
        )
        payload = res.model_dump(mode="json")
        if "items" in payload:
            payload["items"] = _strip_sku_from_items(payload["items"])
        return payload

    def _run_get_recent_orders(
        self,
        args: _StrictToolArgs,
        authenticated_customer_id: str,
        database_url: str | None,
    ) -> dict[str, Any]:
        assert isinstance(args, GetRecentOrdersArgs)
        res = get_recent_orders(
            authenticated_customer_id=authenticated_customer_id,
            limit=args.limit,
            database_url=database_url,
        )
        payload = res.model_dump(mode="json")
        for order in payload.get("orders", []):
            if isinstance(order, dict) and "items" in order:
                order["items"] = _strip_sku_from_items(order["items"])
        payload["next_action"] = (
            "When asking the customer to confirm an item, include its exact order_id, "
            "item_id, product_name, and unit_price_inr. Never ask the customer for item_id."
        )
        return payload

    def _run_check_return_eligibility(
        self,
        args: _StrictToolArgs,
        authenticated_customer_id: str,
        database_url: str | None,
    ) -> dict[str, Any]:
        assert isinstance(args, CheckReturnEligibilityArgs)
        res = check_return_eligibility(
            authenticated_customer_id=authenticated_customer_id,
            order_id=args.order_id,
            item_id=args.item_id,
            reason=args.reason,
            database_url=database_url,
        )
        payload = res.model_dump(mode="json")
        payload["next_action"] = _eligibility_next_action(payload)
        return payload

    def _run_create_refund_request(
        self,
        args: _StrictToolArgs,
        authenticated_customer_id: str,
        database_url: str | None,
    ) -> dict[str, Any]:
        assert isinstance(args, CreateRefundRequestArgs)
        res = create_refund_request(
            authenticated_customer_id=authenticated_customer_id,
            order_id=args.order_id,
            item_id=args.item_id,
            reason=args.reason,
            database_url=database_url,
        )
        payload = res.model_dump(mode="json")
        if payload.get("created") is True:
            payload["next_action"] = (
                "Refund created. Share the exact refund_id, amount_inr, status, "
                "and cite [Policy: §3.1] and [Policy: §4.1]."
            )
        return payload

    def _run_escalate_to_human(
        self,
        args: _StrictToolArgs,
        authenticated_customer_id: str,
        database_url: str | None,
    ) -> dict[str, Any]:
        assert isinstance(args, EscalateToHumanArgs)
        res = escalate_to_human(
            authenticated_customer_id=authenticated_customer_id,
            order_id=args.order_id,
            reason_code=args.reason_code,
            summary=args.summary,
            policy_reference=args.policy_reference,
            database_url=database_url,
        )
        payload = res.model_dump(mode="json")
        if payload.get("created") is True:
            payload["next_action"] = (
                "Escalation ticket created. Share the exact ticket_id, priority, "
                "and cite [Policy: §4.1] and [Policy: §4.3]."
            )
        return payload

    def _run_search_policy(
        self,
        args: _StrictToolArgs,
        _authenticated_customer_id: str,
        database_url: str | None,
    ) -> dict[str, Any]:
        assert isinstance(args, SearchPolicyArgs)
        res = self._policy_search_fn(
            query=args.query,
            top_k=args.top_k,
            database_url=database_url,
        )
        return _serialize_policy_search(res)
