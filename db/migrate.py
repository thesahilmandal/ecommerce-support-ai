import hashlib
from pathlib import Path

from src.core.db import close_pool, get_transaction

DEFAULT_MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


def _compute_checksum(sql_text: str) -> str:
    return hashlib.sha256(sql_text.encode("utf-8")).hexdigest()


def _ensure_migrations_table(database_url: str | None = None) -> None:
    with get_transaction(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version VARCHAR(255) PRIMARY KEY,
                    checksum VARCHAR(64) NOT NULL,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )


def _get_applied_migrations(database_url: str | None = None) -> dict[str, str]:
    with get_transaction(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT version, checksum FROM schema_migrations;")
            return {str(version): str(checksum) for version, checksum in cur.fetchall()}


def run_migrations(
    database_url: str | None = None,
    migrations_dir: Path | None = None,
) -> list[str]:
    """Apply pending numbered SQL migrations in order and return newly applied filenames."""
    target_dir = migrations_dir or DEFAULT_MIGRATIONS_DIR
    migration_files = sorted(target_dir.glob("*.sql"))

    _ensure_migrations_table(database_url)
    applied = _get_applied_migrations(database_url)

    newly_applied: list[str] = []

    for migration_path in migration_files:
        version = migration_path.name
        sql_text = migration_path.read_text(encoding="utf-8")
        checksum = _compute_checksum(sql_text)

        if version in applied:
            if applied[version] != checksum:
                raise RuntimeError(
                    f"Checksum mismatch for already-applied migration '{version}'. "
                    "Do not modify applied migrations; create a new numbered SQL file instead."
                )
            continue

        with get_transaction(database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(sql_text)
                cur.execute(
                    "INSERT INTO schema_migrations (version, checksum) VALUES (%s, %s);",
                    (version, checksum),
                )

        newly_applied.append(version)

    return newly_applied


if __name__ == "__main__":
    applied_now = run_migrations()
    if applied_now:
        print(f"Applied {len(applied_now)} migration(s): {', '.join(applied_now)}")
    else:
        print("Database is already up to date (0 new migrations applied).")
    close_pool()
