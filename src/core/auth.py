import re

from pydantic import BaseModel

from src.core.db import get_connection

_CUSTOMER_ID_PATTERN = re.compile(r"^CUST-[0-9]{4,10}$")


class AuthenticationError(Exception):
    """Raised when an auth header or token cannot be resolved to a verified customer."""


class AuthenticatedCustomer(BaseModel):
    """Server-verified customer identity passed into all deterministic tools."""

    customer_id: str
    name: str
    email: str
    tier: str


def _extract_customer_id(auth_value: str | None) -> str:
    if auth_value is None:
        raise AuthenticationError("Missing authentication header or customer token.")

    cleaned = auth_value.strip()
    if cleaned.lower().startswith("bearer "):
        cleaned = cleaned[7:].strip()

    if not _CUSTOMER_ID_PATTERN.fullmatch(cleaned):
        raise AuthenticationError("Invalid customer token format.")

    return cleaned


def resolve_authenticated_customer(
    auth_value: str | None,
    database_url: str | None = None,
) -> AuthenticatedCustomer:
    """Resolve an auth header/token strictly to a verified customer record in PostgreSQL."""
    customer_id = _extract_customer_id(auth_value)

    with get_connection(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT customer_id, name, email, tier
                FROM customers
                WHERE customer_id = %s;
                """,
                (customer_id,),
            )
            row = cur.fetchone()

    if row is None:
        raise AuthenticationError(f"Unknown customer identity: {customer_id}")

    return AuthenticatedCustomer(
        customer_id=str(row[0]),
        name=str(row[1]),
        email=str(row[2]),
        tier=str(row[3]),
    )
