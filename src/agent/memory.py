from datetime import datetime
from typing import Literal

import psycopg
from pydantic import BaseModel

from src.core.db import get_connection, get_transaction

MessageRole = Literal["user", "assistant", "system", "tool"]

DEFAULT_MAX_TURNS = 8
MAX_SESSION_ID_LENGTH = 64


class ChatMessageRecord(BaseModel):
    """Persisted conversation turn row from chat_messages."""

    message_id: int
    session_id: str
    role: MessageRole
    content: str
    created_at: datetime


def _validate_session_inputs(session_id: str, authenticated_customer_id: str) -> tuple[str, str]:
    clean_session = session_id.strip()
    clean_customer = authenticated_customer_id.strip()
    if not clean_session:
        raise ValueError("session_id cannot be empty.")
    if len(clean_session) > MAX_SESSION_ID_LENGTH:
        raise ValueError(f"session_id cannot exceed {MAX_SESSION_ID_LENGTH} characters.")
    if not clean_customer:
        raise ValueError("authenticated_customer_id cannot be empty.")
    return clean_session, clean_customer


def _ensure_session_in_cursor(
    cur: psycopg.Cursor,
    session_id: str,
    authenticated_customer_id: str,
) -> None:
    """Create chat_sessions row if missing, or verify ownership if it already exists."""
    cur.execute(
        """
        SELECT customer_id
        FROM chat_sessions
        WHERE session_id = %s
        FOR UPDATE
        """,
        (session_id,),
    )
    row = cur.fetchone()
    if row is None:
        cur.execute(
            """
            INSERT INTO chat_sessions (session_id, customer_id)
            VALUES (%s, %s)
            """,
            (session_id, authenticated_customer_id),
        )
        return

    owner_customer_id = str(row[0])
    if owner_customer_id != authenticated_customer_id:
        raise PermissionError("Session does not belong to the authenticated customer.")


def ensure_session(
    session_id: str,
    authenticated_customer_id: str,
    *,
    database_url: str | None = None,
) -> str:
    """Ensure a chat session exists in Postgres and belongs to authenticated_customer_id."""
    clean_session, clean_customer = _validate_session_inputs(
        session_id, authenticated_customer_id
    )
    with get_transaction(database_url) as conn:
        with conn.cursor() as cur:
            _ensure_session_in_cursor(cur, clean_session, clean_customer)
    return clean_session


def load_recent_messages(
    session_id: str,
    authenticated_customer_id: str,
    *,
    max_turns: int = DEFAULT_MAX_TURNS,
    include_roles: tuple[MessageRole, ...] = ("user", "assistant"),
    database_url: str | None = None,
) -> list[ChatMessageRecord]:
    """Load the newest rolling window (up to max_turns * 2 messages) in chronological order."""
    clean_session, clean_customer = _validate_session_inputs(
        session_id, authenticated_customer_id
    )
    if max_turns < 1:
        raise ValueError("max_turns must be at least 1.")
    if not include_roles:
        return []

    max_messages = max_turns * 2

    with get_connection(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT customer_id
                FROM chat_sessions
                WHERE session_id = %s
                """,
                (clean_session,),
            )
            session_row = cur.fetchone()
            if session_row is None:
                return []

            if str(session_row[0]) != clean_customer:
                raise PermissionError("Session does not belong to the authenticated customer.")

            cur.execute(
                """
                SELECT message_id, session_id, role, content, created_at
                FROM chat_messages
                WHERE session_id = %s
                  AND role = ANY(%s)
                ORDER BY message_id DESC
                LIMIT %s
                """,
                (clean_session, list(include_roles), max_messages),
            )
            rows = cur.fetchall()

    # Reverse DESC query output into chronological (oldest-to-newest) order
    records = [
        ChatMessageRecord(
            message_id=int(row[0]),
            session_id=str(row[1]),
            role=str(row[2]),  # type: ignore[arg-type]
            content=str(row[3]),
            created_at=row[4],
        )
        for row in reversed(rows)
    ]
    return records


def format_history_for_llm(messages: list[ChatMessageRecord]) -> list[dict[str, str]]:
    """Convert stored ChatMessageRecords into OpenAI chat message dicts."""
    return [{"role": msg.role, "content": msg.content} for msg in messages]


def append_message(
    session_id: str,
    authenticated_customer_id: str,
    role: MessageRole,
    content: str,
    *,
    database_url: str | None = None,
) -> ChatMessageRecord:
    """Persist a single message row after enforcing session ownership."""
    clean_session, clean_customer = _validate_session_inputs(
        session_id, authenticated_customer_id
    )
    clean_content = content.strip()
    if not clean_content:
        raise ValueError("Message content cannot be empty.")

    with get_transaction(database_url) as conn:
        with conn.cursor() as cur:
            _ensure_session_in_cursor(cur, clean_session, clean_customer)
            cur.execute(
                """
                INSERT INTO chat_messages (session_id, role, content)
                VALUES (%s, %s, %s)
                RETURNING message_id, session_id, role, content, created_at
                """,
                (clean_session, role, clean_content),
            )
            row = cur.fetchone()
            cur.execute(
                """
                UPDATE chat_sessions
                SET updated_at = NOW()
                WHERE session_id = %s
                """,
                (clean_session,),
            )

    if row is None:
        raise RuntimeError("Failed to persist chat message.")

    return ChatMessageRecord(
        message_id=int(row[0]),
        session_id=str(row[1]),
        role=str(row[2]),  # type: ignore[arg-type]
        content=str(row[3]),
        created_at=row[4],
    )


def save_turn(
    session_id: str,
    authenticated_customer_id: str,
    user_message: str,
    assistant_reply: str,
    *,
    database_url: str | None = None,
) -> tuple[ChatMessageRecord, ChatMessageRecord]:
    """Atomically save a user message and assistant reply pair into Postgres."""
    clean_session, clean_customer = _validate_session_inputs(
        session_id, authenticated_customer_id
    )
    clean_user = user_message.strip()
    clean_assistant = assistant_reply.strip()
    if not clean_user or not clean_assistant:
        raise ValueError("Both user_message and assistant_reply must be non-empty.")

    with get_transaction(database_url) as conn:
        with conn.cursor() as cur:
            _ensure_session_in_cursor(cur, clean_session, clean_customer)
            cur.execute(
                """
                INSERT INTO chat_messages (session_id, role, content)
                VALUES (%s, 'user', %s)
                RETURNING message_id, session_id, role, content, created_at
                """,
                (clean_session, clean_user),
            )
            user_row = cur.fetchone()

            cur.execute(
                """
                INSERT INTO chat_messages (session_id, role, content)
                VALUES (%s, 'assistant', %s)
                RETURNING message_id, session_id, role, content, created_at
                """,
                (clean_session, clean_assistant),
            )
            assistant_row = cur.fetchone()

            cur.execute(
                """
                UPDATE chat_sessions
                SET updated_at = NOW()
                WHERE session_id = %s
                """,
                (clean_session,),
            )

    if user_row is None or assistant_row is None:
        raise RuntimeError("Failed to persist conversation turn.")

    return (
        ChatMessageRecord(
            message_id=int(user_row[0]),
            session_id=str(user_row[1]),
            role=str(user_row[2]),  # type: ignore[arg-type]
            content=str(user_row[3]),
            created_at=user_row[4],
        ),
        ChatMessageRecord(
            message_id=int(assistant_row[0]),
            session_id=str(assistant_row[1]),
            role=str(assistant_row[2]),  # type: ignore[arg-type]
            content=str(assistant_row[3]),
            created_at=assistant_row[4],
        ),
    )


def delete_session(
    session_id: str,
    authenticated_customer_id: str,
    *,
    database_url: str | None = None,
) -> bool:
    """Delete a chat session (and cascade messages) only if owned by the customer."""
    clean_session, clean_customer = _validate_session_inputs(
        session_id, authenticated_customer_id
    )
    with get_transaction(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                DELETE FROM chat_sessions
                WHERE session_id = %s
                  AND customer_id = %s
                """,
                (clean_session, clean_customer),
            )
            return cur.rowcount > 0
