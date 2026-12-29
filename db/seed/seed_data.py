from decimal import Decimal

from src.core.db import close_pool, get_transaction

# (customer_id, name, email, phone, tier)
CUSTOMERS: list[tuple[str, str, str, str, str]] = [
    ("CUST-1001", "Priya Sharma", "priya.sharma@example.in", "+91-9876543210", "plus"),
    ("CUST-1002", "Arjun Mehta", "arjun.mehta@example.in", "+91-9811223344", "vip"),
    ("CUST-1003", "Vikram Rao", "vikram.rao@example.in", "+91-9820112233", "standard"),
    ("CUST-1004", "Neha Verma", "neha.verma@example.in", "+91-9899001122", "plus"),
    ("CUST-1005", "Ananya Iyer", "ananya.iyer@example.in", "+91-9845012345", "standard"),
    ("CUST-1006", "Rohan Kapoor", "rohan.kapoor@example.in", "+91-9810998877", "standard"),
    ("CUST-1007", "Kavita Nair", "kavita.nair@example.in", "+91-9847055667", "plus"),
    ("CUST-1008", "Siddharth Joshi", "siddharth.joshi@example.in", "+91-9823044556", "standard"),
    ("CUST-1009", "Meera Krishnan", "meera.krishnan@example.in", "+91-9840077889", "vip"),
    ("CUST-1010", "Aditya Kulkarni", "aditya.kulkarni@example.in", "+91-9860033445", "standard"),
    ("CUST-1011", "Divya Menon", "divya.menon@example.in", "+91-9846022334", "plus"),
    ("CUST-1012", "Rahul Desai", "rahul.desai@example.in", "+91-9825066778", "standard"),
]

# (order_id, customer_id, order_days_ago, delivery_days_ago,
#  status, courier_name, expected_offset_days, total_amount_inr)
ORDERS: list[tuple[str, str, int, int | None, str, str, int, Decimal]] = [
    ("ORD-1001", "CUST-1001", 9, 5, "delivered", "Delhivery Express", -5, Decimal("1499.00")),
    ("ORD-1002", "CUST-1001", 14, 11, "delivered", "BlueDart", -11, Decimal("399.00")),
    ("ORD-1003", "CUST-1002", 7, 3, "delivered", "BlueDart Air", -3, Decimal("48000.00")),
    (
        "ORD-1004",
        "CUST-1002",
        4,
        None,
        "in_transit",
        "Delhivery Express (24h Festive Delay)",
        1,
        Decimal("899.00"),
    ),
    ("ORD-1005", "CUST-1003", 49, 45, "delivered", "XpressBees", -45, Decimal("6000.00")),
    ("ORD-1006", "CUST-1004", 8, 4, "delivered", "Shadowfax", -4, Decimal("3297.00")),
    ("ORD-1007", "CUST-1005", 5, 2, "delivered", "Delhivery Surface", -2, Decimal("699.00")),
    ("ORD-1008", "CUST-1006", 8, 4, "delivered", "BlueDart", -4, Decimal("1299.00")),
    (
        "ORD-1009",
        "CUST-1007",
        5,
        None,
        "in_transit",
        "Delhivery Express (24h Festive Delay)",
        1,
        Decimal("1098.00"),
    ),
    (
        "ORD-1010",
        "CUST-1008",
        4,
        None,
        "in_transit",
        "BlueDart (24h Festive Delay)",
        1,
        Decimal("1199.00"),
    ),
    (
        "ORD-1011",
        "CUST-1009",
        3,
        None,
        "shipped",
        "XpressBees (24h Festive Delay)",
        2,
        Decimal("849.00"),
    ),
    ("ORD-1012", "CUST-1010", 11, 7, "delivered", "Delhivery Express", -7, Decimal("2000.00")),
    ("ORD-1013", "CUST-1010", 6, 2, "delivered", "BlueDart", -2, Decimal("2000.01")),
    ("ORD-1014", "CUST-1011", 12, 8, "delivered", "XpressBees", -8, Decimal("1450.00")),
    ("ORD-1015", "CUST-1012", 18, 14, "delivered", "Shadowfax", -14, Decimal("1399.00")),
    ("ORD-1016", "CUST-1012", 19, 15, "delivered", "Delhivery Surface", -15, Decimal("1899.00")),
    ("ORD-1017", "CUST-1005", 5, 2, "delivered", "Delhivery Surface", -2, Decimal("599.00")),
    (
        "ORD-1018",
        "CUST-1004",
        3,
        None,
        "out_for_delivery",
        "Shadowfax Local",
        0,
        Decimal("749.00"),
    ),
    ("ORD-1019", "CUST-1006", 8, 4, "delivered", "BlueDart Air", -4, Decimal("5499.00")),
    ("ORD-1020", "CUST-1007", 1, None, "processing", "Delhivery Express", 4, Decimal("1650.00")),
    ("ORD-1021", "CUST-1008", 6, None, "cancelled", "XpressBees", -2, Decimal("1299.00")),
    ("ORD-1022", "CUST-1009", 6, 2, "delivered", "BlueDart Air", -2, Decimal("14999.00")),
    ("ORD-1023", "CUST-1003", 7, 3, "delivered", "Delhivery Express", -3, Decimal("999.00")),
    ("ORD-1024", "CUST-1011", 9, 5, "delivered", "Shadowfax", -5, Decimal("1799.00")),
    (
        "ORD-1025",
        "CUST-1001",
        4,
        None,
        "in_transit",
        "Delhivery Express (24h Festive Delay)",
        1,
        Decimal("499.00"),
    ),
    ("ORD-1026", "CUST-1002", 16, 12, "returned", "BlueDart", -12, Decimal("1099.00")),
]

# (item_id, order_id, sku, product_name, category, quantity, unit_price_inr, is_opened_consumable)
ORDER_ITEMS: list[tuple[str, str, str, str, str, int, Decimal, bool]] = [
    (
        "ITEM-1001-1",
        "ORD-1001",
        "SKU-AUD-141",
        "boAt Airdopes 141 Bluetooth Earbuds",
        "electronics",
        1,
        Decimal("1499.00"),
        False,
    ),
    (
        "ITEM-1002-1",
        "ORD-1002",
        "SKU-ACC-204",
        "Type-C Fast Charging Cable 1.5m",
        "accessories",
        1,
        Decimal("399.00"),
        False,
    ),
    (
        "ITEM-1003-1",
        "ORD-1003",
        "SKU-LAP-900",
        "AeroBook Pro 14 Laptop (16GB/512GB)",
        "electronics",
        1,
        Decimal("48000.00"),
        False,
    ),
    (
        "ITEM-1004-1",
        "ORD-1004",
        "SKU-ACC-312",
        "Padded Laptop Sleeve 14-inch",
        "accessories",
        1,
        Decimal("899.00"),
        False,
    ),
    (
        "ITEM-1005-1",
        "ORD-1005",
        "SKU-APP-505",
        "Alpine Insulated Winter Jacket",
        "apparel",
        1,
        Decimal("6000.00"),
        False,
    ),
    (
        "ITEM-1006-1",
        "ORD-1006",
        "SKU-APP-110",
        "Cotton Oxford Shirt (Blue, M)",
        "apparel",
        1,
        Decimal("799.00"),
        False,
    ),
    (
        "ITEM-1006-2",
        "ORD-1006",
        "SKU-APP-111",
        "Cotton Oxford Shirt (White, M)",
        "apparel",
        1,
        Decimal("799.00"),
        False,
    ),
    (
        "ITEM-1006-3",
        "ORD-1006",
        "SKU-FTW-402",
        "StrideX Running Shoes (UK 8)",
        "footwear",
        1,
        Decimal("1699.00"),
        False,
    ),
    (
        "ITEM-1007-1",
        "ORD-1007",
        "SKU-COS-701",
        "HydraGlow Vitamin C Face Serum 30ml",
        "cosmetics",
        1,
        Decimal("699.00"),
        True,
    ),
    (
        "ITEM-1008-1",
        "ORD-1008",
        "SKU-AUD-208",
        "SonicBeat Wireless Neckband",
        "electronics",
        1,
        Decimal("1299.00"),
        False,
    ),
    (
        "ITEM-1009-1",
        "ORD-1009",
        "SKU-HOM-301",
        "Smart LED Strip Lights 5m",
        "home_kitchen",
        2,
        Decimal("549.00"),
        False,
    ),
    (
        "ITEM-1010-1",
        "ORD-1010",
        "SKU-AUD-315",
        "Portable Bluetooth Mini Speaker",
        "electronics",
        1,
        Decimal("1199.00"),
        False,
    ),
    (
        "ITEM-1011-1",
        "ORD-1011",
        "SKU-HOM-412",
        "Ceramic Coffee Mug Set (4 pcs)",
        "home_kitchen",
        1,
        Decimal("849.00"),
        False,
    ),
    (
        "ITEM-1012-1",
        "ORD-1012",
        "SKU-ELC-610",
        "Mechanical Gaming Keyboard TKL",
        "electronics",
        1,
        Decimal("2000.00"),
        False,
    ),
    (
        "ITEM-1013-1",
        "ORD-1013",
        "SKU-ELC-611",
        "Ergonomic Vertical Wireless Mouse",
        "electronics",
        1,
        Decimal("2000.01"),
        False,
    ),
    (
        "ITEM-1014-1",
        "ORD-1014",
        "SKU-ELC-615",
        "USB-C Multiport Hub 6-in-1",
        "electronics",
        1,
        Decimal("1450.00"),
        False,
    ),
    (
        "ITEM-1015-1",
        "ORD-1015",
        "SKU-APP-220",
        "Slim Fit Chino Trousers (32)",
        "apparel",
        1,
        Decimal("1399.00"),
        False,
    ),
    (
        "ITEM-1016-1",
        "ORD-1016",
        "SKU-APP-221",
        "Merino Crewneck Sweater (L)",
        "apparel",
        1,
        Decimal("1899.00"),
        False,
    ),
    (
        "ITEM-1017-1",
        "ORD-1017",
        "SKU-COS-709",
        "Mineral Sunscreen SPF 50 (Sealed)",
        "cosmetics",
        1,
        Decimal("599.00"),
        False,
    ),
    (
        "ITEM-1018-1",
        "ORD-1018",
        "SKU-HOM-518",
        "Stainless Steel Insulated Bottle 1L",
        "home_kitchen",
        1,
        Decimal("749.00"),
        False,
    ),
    (
        "ITEM-1019-1",
        "ORD-1019",
        "SKU-FTW-810",
        "Carbon-Plate Marathon Trainers (UK 9)",
        "footwear",
        1,
        Decimal("5499.00"),
        False,
    ),
    (
        "ITEM-1020-1",
        "ORD-1020",
        "SKU-HOM-602",
        "Non-Stick Cast Iron Skillet 26cm",
        "home_kitchen",
        1,
        Decimal("1650.00"),
        False,
    ),
    (
        "ITEM-1021-1",
        "ORD-1021",
        "SKU-ACC-710",
        "Polarized Wayfarer Sunglasses",
        "accessories",
        1,
        Decimal("1299.00"),
        False,
    ),
    (
        "ITEM-1022-1",
        "ORD-1022",
        "SKU-AUD-990",
        "Noise-Cancelling Over-Ear Headphones",
        "electronics",
        1,
        Decimal("14999.00"),
        False,
    ),
    (
        "ITEM-1023-1",
        "ORD-1023",
        "SKU-ACC-801",
        "Leather Minimalist Wallet",
        "accessories",
        1,
        Decimal("999.00"),
        False,
    ),
    (
        "ITEM-1024-1",
        "ORD-1024",
        "SKU-HOM-711",
        "Desk Organizer Bamboo Tray",
        "home_kitchen",
        1,
        Decimal("649.00"),
        False,
    ),
    (
        "ITEM-1024-2",
        "ORD-1024",
        "SKU-ACC-712",
        "Braided Laptop Stand Aluminum",
        "accessories",
        1,
        Decimal("1150.00"),
        False,
    ),
    (
        "ITEM-1025-1",
        "ORD-1025",
        "SKU-HOM-820",
        "Festive Copper String Lights",
        "home_kitchen",
        1,
        Decimal("499.00"),
        False,
    ),
    (
        "ITEM-1026-1",
        "ORD-1026",
        "SKU-ELC-850",
        "Wireless Presenter Clicker",
        "electronics",
        1,
        Decimal("1099.00"),
        False,
    ),
]

# Pre-seeded approved refund for duplicate-refund firewall testing
SEED_REFUNDS: list[tuple[str, str, str, str, Decimal, str, str]] = [
    (
        "REF-SEED-001",
        "ORD-1008",
        "ITEM-1008-1",
        "CUST-1006",
        Decimal("1299.00"),
        "Charging port dead on arrival",
        "approved",
    ),
]


def seed_database(database_url: str | None = None) -> dict[str, int]:
    """Idempotently seed customers, relative-date orders, items, and baseline refunds."""
    with get_transaction(database_url) as conn:
        with conn.cursor() as cur:
            for customer in CUSTOMERS:
                cur.execute(
                    """
                    INSERT INTO customers (customer_id, name, email, phone, tier)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (customer_id) DO UPDATE SET
                        name = EXCLUDED.name,
                        email = EXCLUDED.email,
                        phone = EXCLUDED.phone,
                        tier = EXCLUDED.tier;
                    """,
                    customer,
                )

            for order in ORDERS:
                cur.execute(
                    """
                    INSERT INTO orders (
                        order_id,
                        customer_id,
                        order_date,
                        delivery_date,
                        status,
                        courier_name,
                        expected_delivery_date,
                        total_amount_inr
                    )
                    VALUES (
                        %s,
                        %s,
                        CURRENT_DATE - %s::int,
                        CURRENT_DATE - %s::int,
                        %s,
                        %s,
                        CURRENT_DATE + %s::int,
                        %s
                    )
                    ON CONFLICT (order_id) DO UPDATE SET
                        customer_id = EXCLUDED.customer_id,
                        order_date = EXCLUDED.order_date,
                        delivery_date = EXCLUDED.delivery_date,
                        status = EXCLUDED.status,
                        courier_name = EXCLUDED.courier_name,
                        expected_delivery_date = EXCLUDED.expected_delivery_date,
                        total_amount_inr = EXCLUDED.total_amount_inr;
                    """,
                    order,
                )

            for item in ORDER_ITEMS:
                cur.execute(
                    """
                    INSERT INTO order_items (
                        item_id,
                        order_id,
                        sku,
                        product_name,
                        category,
                        quantity,
                        unit_price_inr,
                        is_opened_consumable
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (item_id) DO UPDATE SET
                        order_id = EXCLUDED.order_id,
                        sku = EXCLUDED.sku,
                        product_name = EXCLUDED.product_name,
                        category = EXCLUDED.category,
                        quantity = EXCLUDED.quantity,
                        unit_price_inr = EXCLUDED.unit_price_inr,
                        is_opened_consumable = EXCLUDED.is_opened_consumable;
                    """,
                    item,
                )

            for refund in SEED_REFUNDS:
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
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (refund_id) DO UPDATE SET
                        order_id = EXCLUDED.order_id,
                        item_id = EXCLUDED.item_id,
                        customer_id = EXCLUDED.customer_id,
                        amount_inr = EXCLUDED.amount_inr,
                        reason = EXCLUDED.reason,
                        status = EXCLUDED.status;
                    """,
                    refund,
                )

            cur.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM customers),
                    (SELECT COUNT(*) FROM orders),
                    (SELECT COUNT(*) FROM order_items),
                    (SELECT COUNT(*) FROM refund_requests);
                """
            )
            counts = cur.fetchone()

    assert counts is not None
    return {
        "customers": int(counts[0]),
        "orders": int(counts[1]),
        "order_items": int(counts[2]),
        "refund_requests": int(counts[3]),
    }


if __name__ == "__main__":
    summary = seed_database()
    print(f"Seed complete: {summary}")
    close_pool()
