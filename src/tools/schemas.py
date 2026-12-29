from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel

from src.tools.rules import AUTO_REFUND_CAP_INR, EligibilityVerdict, EscalationPriority


class OrderItemSummary(BaseModel):
    """Single line item belonging to a customer order."""

    item_id: str
    sku: str
    product_name: str
    category: str
    quantity: int
    unit_price_inr: Decimal
    line_total_inr: Decimal
    is_opened_consumable: bool


class OrderSummary(BaseModel):
    """Order metadata and line items strictly scoped to the authenticated customer."""

    order_id: str
    status: str
    order_date: date
    delivery_date: date | None
    expected_delivery_date: date
    courier_name: str
    total_amount_inr: Decimal
    days_since_delivery: int | None
    items: list[OrderItemSummary]


class RecentOrdersResult(BaseModel):
    """Output contract for get_recent_orders."""

    customer_id: str
    order_count: int
    orders: list[OrderSummary]


class OrderStatusResult(BaseModel):
    """Output contract for get_order_status (never leaks foreign order existence)."""

    found: bool
    status_code: Literal["OK", "NOT_FOUND"]
    order: OrderSummary | None = None
    message: str


class ReturnEligibilityResult(BaseModel):
    """Output contract for check_return_eligibility with exact numeric facts."""

    verdict: EligibilityVerdict
    eligible_for_auto_refund: bool
    order_id: str
    item_id: str
    product_name: str | None = None
    category: str | None = None
    days_since_delivery: int | None = None
    max_return_window_days: int | None = None
    item_amount_inr: Decimal | None = None
    auto_refund_cap_inr: Decimal = AUTO_REFUND_CAP_INR
    reason_detail: str


class RefundRequestResult(BaseModel):
    """Output contract for create_refund_request."""

    created: bool
    verdict: EligibilityVerdict
    refund_id: str | None = None
    order_id: str
    item_id: str
    amount_inr: Decimal | None = None
    status: str | None = None
    reason_detail: str


class EscalationTicketResult(BaseModel):
    """Output contract for escalate_to_human."""

    created: bool
    ticket_id: str | None = None
    order_id: str | None = None
    priority: EscalationPriority | None = None
    reason_code: str
    policy_reference: str | None = None
    status: str | None = None
    message: str
