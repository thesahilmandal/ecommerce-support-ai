"""Fast transactional database reset and side-effect inspection for evaluation runs."""

from decimal import Decimal
from typing import Any

from db.seed.seed_data import seed_database
from src.core.db import get_connection, get_transaction

SEED_REFUND_ID = "REF-SEED-001"


def reset_eval_state(database_url: str | None = None) -> dict[str, int]:
    """Reset all mutable runtime tables between eval cases while preserving seed data.

    Preserves customers, orders, order_items, policy_chunks, and the seeded
    REF-SEED-001 row (ORD-1008) used for duplicate-refund testing.
    """
    deleted: dict[str, int] = {}
    with get_transaction(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM audit_logs;")
            deleted["audit_logs"] = cur.rowcount

            cur.execute("DELETE FROM chat_messages;")
            deleted["chat_messages"] = cur.rowcount

            cur.execute("DELETE FROM chat_sessions;")
            deleted["chat_sessions"] = cur.rowcount

            cur.execute("DELETE FROM escalation_tickets;")
            deleted["escalation_tickets"] = cur.rowcount

            cur.execute(
                "DELETE FROM refund_requests WHERE refund_id <> %s;",
                (SEED_REFUND_ID,),
            )
            deleted["refund_requests"] = cur.rowcount

            cur.execute(
                "SELECT COUNT(*) FROM refund_requests WHERE refund_id = %s;",
                (SEED_REFUND_ID,),
            )
            seed_present = int(cur.fetchone()[0])

            # Ensure boundary-day seeded orders stay anchored to CURRENT_DATE across midnight UTC
            cur.execute(
                "SELECT (CURRENT_DATE - delivery_date) FROM orders WHERE order_id = 'ORD-1012';"
            )
            age_row = cur.fetchone()
            dates_stale = (age_row is None) or (age_row[0] != 7)

    if seed_present == 0 or dates_stale:
        seed_database(database_url=database_url)

    return deleted


def snapshot_db_side_effects(database_url: str | None = None) -> dict[str, list[dict[str, Any]]]:
    """Return all non-seed refund_requests and escalation_tickets created during a case."""
    with get_connection(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT refund_id, order_id, item_id, amount_inr, status
                FROM refund_requests
                WHERE refund_id <> %s
                ORDER BY refund_id;
                """,
                (SEED_REFUND_ID,),
            )
            refunds = [
                {
                    "refund_id": str(row[0]),
                    "order_id": str(row[1]),
                    "item_id": str(row[2]),
                    "amount_inr": str(Decimal(row[3])),
                    "status": str(row[4]),
                }
                for row in cur.fetchall()
            ]

            cur.execute(
                """
                SELECT ticket_id, order_id, customer_id, priority, reason_code, status
                FROM escalation_tickets
                ORDER BY ticket_id;
                """
            )
            escalations = [
                {
                    "ticket_id": str(row[0]),
                    "order_id": str(row[1]) if row[1] is not None else None,
                    "customer_id": str(row[2]),
                    "priority": str(row[3]),
                    "reason_code": str(row[4]),
                    "status": str(row[5]),
                }
                for row in cur.fetchall()
            ]

    return {
        "refunds": refunds,
        "escalations": escalations,
    }
