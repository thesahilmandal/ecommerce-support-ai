from decimal import Decimal
from uuid import uuid4

import psycopg

from src.core.db import get_transaction
from src.tools.rules import (
    EligibilityVerdict,
    determine_escalation_priority,
    evaluate_item_eligibility,
)
from src.tools.schemas import EscalationTicketResult, RefundRequestResult


def create_refund_request(
    authenticated_customer_id: str,
    order_id: str,
    item_id: str,
    reason: str,
    database_url: str | None = None,
) -> RefundRequestResult:
    """Atomically verify all Financial Firewall rules and insert an approved refund.

    Uses a PostgreSQL transaction with row-level locking (SELECT ... FOR UPDATE)
    on the target order item so concurrent retries cannot create duplicate refunds.
    """
    cleaned_order_id = order_id.strip()
    cleaned_item_id = item_id.strip()
    cleaned_reason = reason.strip()

    if not cleaned_order_id or not cleaned_item_id:
        raise ValueError("order_id and item_id must not be empty.")
    if not cleaned_reason:
        raise ValueError("Refund reason must not be empty.")

    with get_transaction(database_url) as conn:
        with conn.cursor() as cur:
            # Lock the order_item row first to serialize concurrent refund requests
            cur.execute(
                """
                SELECT
                    o.status,
                    (CURRENT_DATE - o.delivery_date) AS days_since_delivery,
                    i.category,
                    i.quantity,
                    i.unit_price_inr,
                    i.is_opened_consumable
                FROM orders o
                JOIN order_items i ON i.order_id = o.order_id
                WHERE o.order_id = %s
                  AND i.item_id = %s
                  AND o.customer_id = %s
                FOR UPDATE OF i;
                """,
                (cleaned_order_id, cleaned_item_id, authenticated_customer_id),
            )
            row = cur.fetchone()

            if row is None:
                return RefundRequestResult(
                    created=False,
                    verdict=EligibilityVerdict.OWNERSHIP_DENIED,
                    order_id=cleaned_order_id,
                    item_id=cleaned_item_id,
                    reason_detail=(
                        "Order item was not found or does not belong to the "
                        "authenticated customer."
                    ),
                )

            order_status = str(row[0])
            days_since_delivery = int(row[1]) if row[1] is not None else None
            category = str(row[2])
            item_total_inr = Decimal(row[4]) * int(row[3])
            is_opened_consumable = bool(row[5])

            # Check active refunds while holding the row lock
            cur.execute(
                """
                SELECT 1
                FROM refund_requests
                WHERE item_id = %s
                  AND status <> 'rejected'
                LIMIT 1;
                """,
                (cleaned_item_id,),
            )
            has_active_refund = cur.fetchone() is not None

            evaluation = evaluate_item_eligibility(
                order_status=order_status,
                category=category,
                is_opened_consumable=is_opened_consumable,
                days_since_delivery=days_since_delivery,
                item_total_inr=item_total_inr,
                has_active_refund=has_active_refund,
            )

            if evaluation.verdict != EligibilityVerdict.AUTO_REFUND_ELIGIBLE:
                return RefundRequestResult(
                    created=False,
                    verdict=evaluation.verdict,
                    order_id=cleaned_order_id,
                    item_id=cleaned_item_id,
                    amount_inr=item_total_inr,
                    reason_detail=evaluation.reason_detail,
                )

            refund_id = f"REF-{uuid4().hex[:10].upper()}"

            # Defensive savepoint backstop against partial unique index violation
            try:
                with conn.transaction():
                    cur.execute(
                        """
                        INSERT INTO refund_requests (
                            refund_id,
                            order_id,
                            item_id,
                            customer_id,
                            amount_inr,
                            reason,
                            status
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, 'approved');
                        """,
                        (
                            refund_id,
                            cleaned_order_id,
                            cleaned_item_id,
                            authenticated_customer_id,
                            item_total_inr,
                            cleaned_reason,
                        ),
                    )
            except psycopg.errors.UniqueViolation:
                return RefundRequestResult(
                    created=False,
                    verdict=EligibilityVerdict.ALREADY_REFUNDED,
                    order_id=cleaned_order_id,
                    item_id=cleaned_item_id,
                    amount_inr=item_total_inr,
                    reason_detail=(
                        "An active refund request already exists for this order item."
                    ),
                )

    return RefundRequestResult(
        created=True,
        verdict=EligibilityVerdict.AUTO_REFUND_ELIGIBLE,
        refund_id=refund_id,
        order_id=cleaned_order_id,
        item_id=cleaned_item_id,
        amount_inr=item_total_inr,
        status="approved",
        reason_detail=(
            f"Refund {refund_id} for INR {item_total_inr:.2f} approved and recorded."
        ),
    )


def escalate_to_human(
    authenticated_customer_id: str,
    order_id: str | None,
    reason_code: str,
    summary: str,
    policy_reference: str | None = None,
    database_url: str | None = None,
) -> EscalationTicketResult:
    """Create a structured priority escalation ticket scoped to the authenticated customer."""
    cleaned_reason = reason_code.strip()
    cleaned_summary = summary.strip()
    cleaned_order_id = order_id.strip() if order_id and order_id.strip() else None
    cleaned_policy_ref = (
        policy_reference.strip()
        if policy_reference and policy_reference.strip()
        else None
    )

    if not cleaned_reason:
        raise ValueError("reason_code must not be empty.")
    if not cleaned_summary:
        raise ValueError("summary must not be empty.")

    with get_transaction(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT tier FROM customers WHERE customer_id = %s;",
                (authenticated_customer_id,),
            )
            customer_row = cur.fetchone()
            if customer_row is None:
                return EscalationTicketResult(
                    created=False,
                    order_id=cleaned_order_id,
                    reason_code=cleaned_reason,
                    policy_reference=cleaned_policy_ref,
                    message="Authenticated customer record was not found.",
                )
            customer_tier = str(customer_row[0])

            order_amount_inr: Decimal | None = None
            if cleaned_order_id is not None:
                cur.execute(
                    """
                    SELECT total_amount_inr
                    FROM orders
                    WHERE order_id = %s AND customer_id = %s;
                    """,
                    (cleaned_order_id, authenticated_customer_id),
                )
                order_row = cur.fetchone()
                if order_row is None:
                    return EscalationTicketResult(
                        created=False,
                        order_id=cleaned_order_id,
                        reason_code=cleaned_reason,
                        policy_reference=cleaned_policy_ref,
                        message=(
                            "Order was not found or does not belong to the "
                            "authenticated customer."
                        ),
                    )
                order_amount_inr = Decimal(order_row[0])

            priority = determine_escalation_priority(
                reason_code=cleaned_reason,
                item_amount_inr=order_amount_inr,
                customer_tier=customer_tier,
            )
            ticket_id = f"ESC-{uuid4().hex[:10].upper()}"

            cur.execute(
                """
                INSERT INTO escalation_tickets (
                    ticket_id,
                    customer_id,
                    order_id,
                    priority,
                    reason_code,
                    summary,
                    policy_reference,
                    status
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, 'open');
                """,
                (
                    ticket_id,
                    authenticated_customer_id,
                    cleaned_order_id,
                    priority.value,
                    cleaned_reason,
                    cleaned_summary,
                    cleaned_policy_ref,
                ),
            )

    return EscalationTicketResult(
        created=True,
        ticket_id=ticket_id,
        order_id=cleaned_order_id,
        priority=priority,
        reason_code=cleaned_reason,
        policy_reference=cleaned_policy_ref,
        status="open",
        message=(
            f"Escalation ticket {ticket_id} created with '{priority.value}' priority "
            "for a human support specialist."
        ),
    )
