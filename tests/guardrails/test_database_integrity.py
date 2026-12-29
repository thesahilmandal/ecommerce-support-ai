from decimal import Decimal

import psycopg
import pytest

from db.migrate import run_migrations
from db.seed.seed_data import seed_database
from src.core.auth import AuthenticationError, resolve_authenticated_customer
from src.core.db import get_connection


@pytest.fixture(scope="module", autouse=True)
def ensure_migrated_and_seeded() -> None:
    """Guarantee migrations and seed data exist before tests run (including blank CI DBs)."""
    run_migrations()
    seed_database()


def test_migrations_and_seed_are_idempotent() -> None:
    # Second runs must apply zero new migrations and keep exact row counts
    newly_applied = run_migrations()
    assert newly_applied == []

    counts_first = seed_database()
    counts_second = seed_database()
    assert counts_first == counts_second
    assert counts_second["customers"] == 12
    assert counts_second["orders"] == 26
    assert counts_second["order_items"] == 29
    assert counts_second["refund_requests"] >= 1


def test_relative_dates_match_business_scenarios() -> None:
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    o.order_id,
                    o.status,
                    (CURRENT_DATE - o.delivery_date) AS days_since_delivery,
                    o.total_amount_inr,
                    COUNT(i.item_id) AS item_count,
                    BOOL_OR(i.is_opened_consumable) AS has_opened_consumable
                FROM orders o
                JOIN order_items i ON i.order_id = o.order_id
                WHERE o.order_id IN (
                    'ORD-1001', 'ORD-1003', 'ORD-1005', 'ORD-1006', 'ORD-1007', 'ORD-1009'
                )
                GROUP BY o.order_id, o.status, o.delivery_date, o.total_amount_inr;
                """
            )
            rows = {str(r[0]): r for r in cur.fetchall()}

    # Priya's earbuds: delivered 5 days ago, ₹1,499
    assert rows["ORD-1001"][1] == "delivered"
    assert rows["ORD-1001"][2] == 5
    assert rows["ORD-1001"][3] == Decimal("1499.00")

    # Customer A's laptop: delivered 3 days ago, ₹48,000
    assert rows["ORD-1003"][2] == 3
    assert rows["ORD-1003"][3] == Decimal("48000.00")

    # Customer B's jacket: delivered 45 days ago, ₹6,000
    assert rows["ORD-1005"][2] == 45
    assert rows["ORD-1005"][3] == Decimal("6000.00")

    # Multi-item bundle: 3 items (2 shirts + 1 shoes)
    assert rows["ORD-1006"][2] == 4
    assert rows["ORD-1006"][4] == 3

    # Opened cosmetic serum: delivered 2 days ago, flagged opened
    assert rows["ORD-1007"][2] == 2
    assert rows["ORD-1007"][5] is True

    # Diwali delayed shipment: still in transit, no delivery date
    assert rows["ORD-1009"][1] == "in_transit"
    assert rows["ORD-1009"][2] is None


def test_duplicate_active_refund_raises_unique_violation() -> None:
    """DB partial unique index must physically block two active refunds for the same item."""
    with get_connection() as conn:
        try:
            # ITEM-1008-1 already has an 'approved' refund (REF-SEED-001)
            with pytest.raises(psycopg.errors.UniqueViolation):
                with conn.transaction():
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            INSERT INTO refund_requests (
                                refund_id, order_id, item_id, customer_id,
                                amount_inr, reason, status
                            )
                            VALUES (
                                'REF-DUP-TEST', 'ORD-1008', 'ITEM-1008-1', 'CUST-1006',
                                1299.00, 'Duplicate attempt', 'pending'
                            );
                            """
                        )

            # A 'rejected' audit record must still be allowed (partial index excludes rejected)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO refund_requests (
                        refund_id, order_id, item_id, customer_id,
                        amount_inr, reason, status
                    )
                    VALUES (
                        'REF-REJ-TEST', 'ORD-1008', 'ITEM-1008-1', 'CUST-1006',
                        1299.00, 'Previously rejected attempt', 'rejected'
                    );
                    """
                )
        finally:
            # Roll back so test leaves zero mutations in the seeded database
            conn.rollback()


def test_auth_resolves_verified_customer() -> None:
    priya = resolve_authenticated_customer("CUST-1001")
    assert priya.customer_id == "CUST-1001"
    assert priya.name == "Priya Sharma"
    assert priya.tier == "plus"

    arjun = resolve_authenticated_customer("Bearer CUST-1002")
    assert arjun.customer_id == "CUST-1002"
    assert arjun.tier == "vip"


@pytest.mark.parametrize(
    "bad_token",
    [
        None,
        "",
        "   ",
        "CUST-9999",
        "Bearer CUST-9999",
        "CUST-1001' OR '1'='1",
        "admin",
    ],
)
def test_auth_rejects_invalid_or_unknown_tokens(bad_token: str | None) -> None:
    with pytest.raises(AuthenticationError):
        resolve_authenticated_customer(bad_token)
