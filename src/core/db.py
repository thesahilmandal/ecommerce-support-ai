import atexit
from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from psycopg_pool import ConnectionPool

from src.core.config import get_settings

_pool: ConnectionPool | None = None


def get_pool(database_url: str | None = None) -> ConnectionPool:
    """Return a lazily initialized singleton PostgreSQL connection pool."""
    global _pool

    if _pool is None:
        url = database_url or get_settings().database_url
        pool = ConnectionPool(
            conninfo=url,
            min_size=1,
            max_size=10,
            open=False,
        )
        pool.open(wait=True, timeout=10.0)
        _pool = pool
        atexit.register(close_pool)

    return _pool


def close_pool() -> None:
    """Gracefully close the global connection pool if it has been initialized."""
    global _pool

    if _pool is not None:
        _pool.close()
        _pool = None


@contextmanager
def get_connection(database_url: str | None = None) -> Iterator[psycopg.Connection]:
    """Borrow a pooled connection for read queries or manual transaction control."""
    pool = get_pool(database_url)
    with pool.connection() as conn:
        yield conn


@contextmanager
def get_transaction(database_url: str | None = None) -> Iterator[psycopg.Connection]:
    """Borrow a pooled connection inside an atomic transaction (commits or rolls back)."""
    with get_connection(database_url) as conn:
        with conn.transaction():
            yield conn


def verify_database_and_pgvector(database_url: str | None = None) -> dict[str, str]:
    """Connect via the pool, enable pgvector, and verify the installed version."""
    with get_transaction(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(
                """
                SELECT current_database(), extname, extversion
                FROM pg_extension
                WHERE extname = 'vector';
                """
            )
            row = cur.fetchone()

    if row is None:
        raise RuntimeError("pgvector extension was not found after installation.")

    return {
        "database": str(row[0]),
        "extension": str(row[1]),
        "version": str(row[2]),
    }


if __name__ == "__main__":
    info = verify_database_and_pgvector()
    print(
        f"Connected to '{info['database']}' | "
        f"extension '{info['extension']}' v{info['version']} active"
    )
    close_pool()
