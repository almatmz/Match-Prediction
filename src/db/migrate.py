"""Immutable SQL migrations with checksums and an exclusive PostgreSQL lock."""

import hashlib
from pathlib import Path

from sqlalchemy import text

from src.db.session import engine


def migrate() -> None:
    """Apply new migration files atomically, refuse changed applied migrations."""
    with engine().begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(77221001)"))
        conn.execute(
            text(
                "CREATE TABLE IF NOT EXISTS schema_migrations (name TEXT PRIMARY KEY, sha256 TEXT NOT NULL, applied_at TIMESTAMPTZ DEFAULT now())"
            )
        )
        for path in sorted(Path("migrations").glob("*.sql")):
            sql = path.read_text(encoding="utf-8")
            digest = hashlib.sha256(sql.encode()).hexdigest()
            previous = conn.execute(
                text("SELECT sha256 FROM schema_migrations WHERE name=:n"), {"n": path.name}
            ).scalar()
            if previous and previous != digest:
                raise RuntimeError(f"Applied migration was edited: {path.name}")
            if not previous:
                for statement in sql.split(";"):
                    if statement.strip():
                        conn.exec_driver_sql(statement)
                conn.execute(
                    text("INSERT INTO schema_migrations(name,sha256) VALUES (:n,:s)"),
                    {"n": path.name, "s": digest},
                )
