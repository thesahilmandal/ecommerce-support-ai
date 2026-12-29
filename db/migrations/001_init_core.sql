-- Migration 001: Core e-commerce, financial guardrail, chat memory, and audit schema

CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Customers
CREATE TABLE IF NOT EXISTS customers (
    customer_id VARCHAR(64) PRIMARY KEY,
    name VARCHAR(120) NOT NULL,
    email VARCHAR(255) NOT NULL UNIQUE,
    phone VARCHAR(32) NOT NULL,
    tier VARCHAR(20) NOT NULL DEFAULT 'standard'
        CHECK (tier IN ('standard', 'plus', 'vip')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. Orders
CREATE TABLE IF NOT EXISTS orders (
    order_id VARCHAR(64) PRIMARY KEY,
    customer_id VARCHAR(64) NOT NULL
        REFERENCES customers(customer_id) ON DELETE RESTRICT,
    order_date DATE NOT NULL,
    delivery_date DATE,
    status VARCHAR(32) NOT NULL
        CHECK (status IN (
            'processing',
            'shipped',
            'in_transit',
            'out_for_delivery',
            'delivered',
            'cancelled',
            'returned'
        )),
    courier_name VARCHAR(80) NOT NULL,
    expected_delivery_date DATE NOT NULL,
    total_amount_inr NUMERIC(10, 2) NOT NULL CHECK (total_amount_inr >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (delivery_date IS NULL OR delivery_date >= order_date)
);

-- 3. Order Items (supports partial-item returns inside multi-item bundles)
CREATE TABLE IF NOT EXISTS order_items (
    item_id VARCHAR(64) PRIMARY KEY,
    order_id VARCHAR(64) NOT NULL
        REFERENCES orders(order_id) ON DELETE CASCADE,
    sku VARCHAR(64) NOT NULL,
    product_name VARCHAR(200) NOT NULL,
    category VARCHAR(40) NOT NULL
        CHECK (category IN (
            'electronics',
            'apparel',
            'footwear',
            'cosmetics',
            'home_kitchen',
            'accessories'
        )),
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    unit_price_inr NUMERIC(10, 2) NOT NULL CHECK (unit_price_inr >= 0),
    is_opened_consumable BOOLEAN NOT NULL DEFAULT FALSE
);

-- 4. Refund Requests (with DB-enforced duplicate active refund firewall)
CREATE TABLE IF NOT EXISTS refund_requests (
    refund_id VARCHAR(64) PRIMARY KEY,
    order_id VARCHAR(64) NOT NULL
        REFERENCES orders(order_id) ON DELETE RESTRICT,
    item_id VARCHAR(64) NOT NULL
        REFERENCES order_items(item_id) ON DELETE RESTRICT,
    customer_id VARCHAR(64) NOT NULL
        REFERENCES customers(customer_id) ON DELETE RESTRICT,
    amount_inr NUMERIC(10, 2) NOT NULL CHECK (amount_inr > 0),
    reason TEXT NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'approved'
        CHECK (status IN ('pending', 'approved', 'processed', 'rejected')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Hard financial firewall: at most one non-rejected refund per order item
CREATE UNIQUE INDEX IF NOT EXISTS uq_refund_requests_active_item
    ON refund_requests (item_id)
    WHERE status <> 'rejected';

-- 5. Escalation Tickets (for high-value / complex human handoffs)
CREATE TABLE IF NOT EXISTS escalation_tickets (
    ticket_id VARCHAR(64) PRIMARY KEY,
    customer_id VARCHAR(64) NOT NULL
        REFERENCES customers(customer_id) ON DELETE RESTRICT,
    order_id VARCHAR(64)
        REFERENCES orders(order_id) ON DELETE RESTRICT,
    priority VARCHAR(20) NOT NULL DEFAULT 'normal'
        CHECK (priority IN ('low', 'normal', 'high', 'urgent')),
    reason_code VARCHAR(64) NOT NULL,
    summary TEXT NOT NULL,
    policy_reference VARCHAR(120),
    status VARCHAR(32) NOT NULL DEFAULT 'open'
        CHECK (status IN ('open', 'in_progress', 'resolved', 'closed')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 6. Chat Sessions (multi-turn conversation container scoped to a customer)
CREATE TABLE IF NOT EXISTS chat_sessions (
    session_id VARCHAR(64) PRIMARY KEY,
    customer_id VARCHAR(64) NOT NULL
        REFERENCES customers(customer_id) ON DELETE CASCADE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 7. Chat Messages (ordered conversation turns within a session)
CREATE TABLE IF NOT EXISTS chat_messages (
    message_id BIGSERIAL PRIMARY KEY,
    session_id VARCHAR(64) NOT NULL
        REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
    role VARCHAR(20) NOT NULL
        CHECK (role IN ('user', 'assistant', 'system', 'tool')),
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 8. Audit Logs (structured JSONB execution traces for observability)
CREATE TABLE IF NOT EXISTS audit_logs (
    trace_id VARCHAR(64) PRIMARY KEY,
    session_id VARCHAR(64)
        REFERENCES chat_sessions(session_id) ON DELETE SET NULL,
    customer_id VARCHAR(64) NOT NULL
        REFERENCES customers(customer_id) ON DELETE RESTRICT,
    intent VARCHAR(64),
    model_used VARCHAR(80),
    total_latency_ms INTEGER
        CHECK (total_latency_ms IS NULL OR total_latency_ms >= 0),
    trace_payload JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Performance indexes for hot query paths
CREATE INDEX IF NOT EXISTS idx_orders_customer_date
    ON orders (customer_id, order_date DESC);

CREATE INDEX IF NOT EXISTS idx_order_items_order_id
    ON order_items (order_id);

CREATE INDEX IF NOT EXISTS idx_refund_requests_order_id
    ON refund_requests (order_id);

CREATE INDEX IF NOT EXISTS idx_escalation_tickets_customer_id
    ON escalation_tickets (customer_id);

CREATE INDEX IF NOT EXISTS idx_chat_messages_session_created
    ON chat_messages (session_id, created_at ASC);

CREATE INDEX IF NOT EXISTS idx_audit_logs_customer_created
    ON audit_logs (customer_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_audit_logs_session_id
    ON audit_logs (session_id);
