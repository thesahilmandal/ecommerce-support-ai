import psycopg

from src.core.config import get_settings


def verify_database_and_pgvector(database_url: str | None = None) -> dict[str, str]:
    """Connect to PostgreSQL, enable pgvector, and verify the installed version."""
    url = database_url or get_settings().database_url

    with psycopg.connect(url) as conn:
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
