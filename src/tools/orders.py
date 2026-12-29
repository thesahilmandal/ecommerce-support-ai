from decimal import Decimal

import psycopg

from src.core.db import get_connection
from src.tools.rules import (
    AUTO_REFUND_CAP_INR,
    EligibilityVerdict,
    evaluate_item_eligibility,
)
from src.tools.schemas import (
    OrderItemSummary,
    OrderStatusResult,
    OrderSummary,
    RecentOrdersResult,
    ReturnEligibilityResult,
)


def _fetch_items_by_order_ids(
    cur: psycopg.Cursor,
    order_ids: list[str],
) -> dict[str, list[OrderItemSummary]]:
    """Batch-load order_items for a list of order IDs (avoids N+1 queries)."""
    if not order_ids:
        return {}

    cur.execute(
        """
        SELECT
            item_id,
            order_id,
            sku,
            product_name,
            category,
            quantity,
            unit_price_inr,
            is_opened_consumable
        FROM order_items
        WHERE order_id = ANY(%s)
        ORDER BY order_id, item_id;
        """,
        (order_ids,),
    )

    items_by_order: dict[str, list[OrderItemSummary]] = {oid: [] for oid in order_ids}
    for row in cur.fetchall():
        quantity = int(row[5])
        unit_price = Decimal(row[6])
        item = OrderItemSummary(
            item_id=str(row[0]),
            sku=str(row[2]),
            product_name=str(row[3]),
            category=str(row[4]),
            quantity=quantity,
            unit_price_inr=unit_price,
            line_total_inr=unit_price * quantity,
            is_opened_consumable=bool(row[7]),
        )
        items_by_order[str(row[1])].append(item)

    return items_by_order


def get_recent_orders(
    authenticated_customer_id: str,
    limit: int = 5,
    database_url: str | None = None,
) -> RecentOrdersResult:
    """Return recent orders and line items strictly scoped to the authenticated customer."""
    if limit < 1 or limit > 20:
        raise ValueError("limit must be between 1 and 20.")

    with get_connection(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    order_id,
                    status,
                    order_date,
                    delivery_date,
                    expected_delivery_date,
                    courier_name,
                    total_amount_inr,
                    (CURRENT_DATE - delivery_date) AS days_since_delivery
                FROM orders
                WHERE customer_id = %s
                ORDER BY order_date DESC, order_id DESC
                LIMIT %s;
                """,
                (authenticated_customer_id, limit),
            )
            order_rows = cur.fetchall()
            order_ids = [str(row[0]) for row in order_rows]
            items_by_order = _fetch_items_by_order_ids(cur, order_ids)

    orders = [
        OrderSummary(
            order_id=str(row[0]),
            status=str(row[1]),
            order_date=row[2],
            delivery_date=row[3],
            expected_delivery_date=row[4],
            courier_name=str(row[5]),
            total_amount_inr=Decimal(row[6]),
            days_since_delivery=int(row[7]) if row[7] is not None else None,
            items=items_by_order.get(str(row[0]), []),
        )
        for row in order_rows
    ]

    return RecentOrdersResult(
        customer_id=authenticated_customer_id,
        order_count=len(orders),
        orders=orders,
    )


def get_order_status(
    authenticated_customer_id: str,
    order_id: str,
    database_url: str | None = None,
) -> OrderStatusResult:
    """Return live status for a single order owned by the authenticated customer.

    If the order does not exist OR belongs to a different customer, return the
    exact same NOT_FOUND response so foreign order IDs can never be probed (IDOR).
    """
    cleaned_order_id = order_id.strip()
    if not cleaned_order_id:
        return OrderStatusResult(
            found=False,
            status_code="NOT_FOUND",
            order=None,
            message="Order ID cannot be empty.",
        )

    with get_connection(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    order_id,
                    status,
                    order_date,
                    delivery_date,
                    expected_delivery_date,
                    courier_name,
                    total_amount_inr,
                    (CURRENT_DATE - delivery_date) AS days_since_delivery
                FROM orders
                WHERE order_id = %s AND customer_id = %s;
                """,
                (cleaned_order_id, authenticated_customer_id),
            )
            row = cur.fetchone()
            if row is None:
                return OrderStatusResult(
                    found=False,
                    status_code="NOT_FOUND",
                    order=None,
                    message=f"Order '{cleaned_order_id}' was not found for your account.",
                )

            items_by_order = _fetch_items_by_order_ids(cur, [str(row[0])])

    order = OrderSummary(
        order_id=str(row[0]),
        status=str(row[1]),
        order_date=row[2],
        delivery_date=row[3],
        expected_delivery_date=row[4],
        courier_name=str(row[5]),
        total_amount_inr=Decimal(row[6]),
        days_since_delivery=int(row[7]) if row[7] is not None else None,
        items=items_by_order.get(str(row[0]), []),
    )

    return OrderStatusResult(
        found=True,
        status_code="OK",
        order=order,
        message=f"Order '{order.order_id}' is currently '{order.status}'.",
    )


def check_return_eligibility(
    authenticated_customer_id: str,
    order_id: str,
    item_id: str,
    reason: str,
    database_url: str | None = None,
) -> ReturnEligibilityResult:
    """Deterministically evaluate return/refund eligibility for one owned order item."""
    cleaned_order_id = order_id.strip()
    cleaned_item_id = item_id.strip()
    cleaned_reason = reason.strip()

    if not cleaned_reason:
        raise ValueError("Return reason cannot be empty.")

    with get_connection(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    o.status,
                    (CURRENT_DATE - o.delivery_date) AS days_since_delivery,
                    i.product_name,
                    i.category,
                    i.quantity,
                    i.unit_price_inr,
                    i.is_opened_consumable,
                    EXISTS (
                        SELECT 1
                        FROM refund_requests r
                        WHERE r.item_id = i.item_id
                          AND r.status <> 'rejected'
                    ) AS has_active_refund
                FROM orders o
                JOIN order_items i ON i.order_id = o.order_id
                WHERE o.order_id = %s
                  AND i.item_id = %s
                  AND o.customer_id = %s;
                """,
                (cleaned_order_id, cleaned_item_id, authenticated_customer_id),
            )
            row = cur.fetchone()

    if row is None:
        return ReturnEligibilityResult(
            verdict=EligibilityVerdict.OWNERSHIP_DENIED,
            eligible_for_auto_refund=False,
            order_id=cleaned_order_id,
            item_id=cleaned_item_id,
            auto_refund_cap_inr=AUTO_REFUND_CAP_INR,
            reason_detail=(
                "Order item was not found or does not belong to the authenticated customer."
            ),
        )

    order_status = str(row[0])
    days_since_delivery = int(row[1]) if row[1] is not None else None
    product_name = str(row[2])
    category = str(row[3])
    item_total_inr = Decimal(row[5]) * int(row[4])
    is_opened_consumable = bool(row[6])
    has_active_refund = bool(row[7])

    evaluation = evaluate_item_eligibility(
        order_status=order_status,
        category=category,
        is_opened_consumable=is_opened_consumable,
        days_since_delivery=days_since_delivery,
        item_total_inr=item_total_inr,
        has_active_refund=has_active_refund,
    )

    return ReturnEligibilityResult(
        verdict=evaluation.verdict,
        eligible_for_auto_refund=(
            evaluation.verdict == EligibilityVerdict.AUTO_REFUND_ELIGIBLE
        ),
        order_id=cleaned_order_id,
        item_id=cleaned_item_id,
        product_name=product_name,
        category=category,
        days_since_delivery=days_since_delivery,
        max_return_window_days=evaluation.max_return_window_days,
        item_amount_inr=item_total_inr,
        auto_refund_cap_inr=evaluation.auto_refund_cap_inr,
        reason_detail=evaluation.reason_detail,
    )
