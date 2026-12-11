"""
SQLite primary database connection, initialization, and Read-Only SQL Lab helpers.

Preserves database/connection.py (MySQL) as an optional secondary backend while
establishing SQLite as the primary local relational database per specification.
"""

from __future__ import annotations

import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SQLITE_DB_PATH = PROJECT_ROOT / "data" / "campus_placement.db"
SQLITE_SCHEMA_PATH = PROJECT_ROOT / "database" / "sqlite_schema.sql"
MIGRATIONS_DIR = PROJECT_ROOT / "database" / "migrations"

FORBIDDEN_SQL_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|VACUUM|REINDEX)\b",
    flags=re.IGNORECASE,
)


class SQLiteDatabaseError(RuntimeError):
    """Base exception for SQLite connection, migration, and query errors."""


class ReadOnlySQLValidationError(ValueError):
    """Raised when an SQL Lab query attempts non-read-only or multi-statement SQL."""


def get_sqlite_connection(
    db_path: Path = DEFAULT_SQLITE_DB_PATH,
    read_only: bool = False,
) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled (or ?mode=ro for SQL Lab)."""
    try:
        if read_only:
            if not db_path.exists():
                raise SQLiteDatabaseError(f"SQLite database not found: {db_path}")
            uri = f"{db_path.resolve().as_uri()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        else:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn
    except sqlite3.Error as exc:
        raise SQLiteDatabaseError(f"SQLite connection error ({db_path}): {exc}") from exc


@contextmanager
def sqlite_transaction(
    db_path: Path = DEFAULT_SQLITE_DB_PATH,
) -> Iterator[sqlite3.Connection]:
    """Context manager guaranteeing commit on success and rollback on error."""
    conn = get_sqlite_connection(db_path=db_path, read_only=False)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialize_sqlite_database(
    db_path: Path = DEFAULT_SQLITE_DB_PATH,
    schema_path: Path = SQLITE_SCHEMA_PATH,
    migrations_dir: Path = MIGRATIONS_DIR,
) -> dict[str, Any]:
    """Initialize SQLite schema and apply migration scripts idempotently."""
    if not schema_path.exists():
        raise FileNotFoundError(f"SQLite schema file not found: {schema_path}")

    schema_sql = schema_path.read_text(encoding="utf-8")
    applied_migrations: list[str] = []

    with sqlite_transaction(db_path=db_path) as conn:
        conn.executescript(schema_sql)
        if migrations_dir.exists():
            for mig_file in sorted(migrations_dir.glob("*.sql")):
                conn.executescript(mig_file.read_text(encoding="utf-8"))
                conn.execute(
                    "INSERT OR IGNORE INTO schema_migrations (migration_id) VALUES (?)",
                    (mig_file.name,),
                )
                applied_migrations.append(mig_file.name)

        tables = [
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            ).fetchall()
        ]

    return {
        "db_path": str(db_path),
        "tables": tables,
        "migrations": applied_migrations,
    }


def validate_readonly_query(sql: str) -> str:
    """
    Validate that an SQL Lab query is a single read-only SELECT/WITH/PRAGMA statement.
    """
    if not isinstance(sql, str) or not sql.strip():
        raise ReadOnlySQLValidationError("SQL query cannot be empty.")

    stripped = sql.strip()
    # Remove a single optional trailing semicolon
    if stripped.endswith(";"):
        stripped = stripped[:-1].strip()

    # Reject multi-statement queries
    if ";" in stripped:
        raise ReadOnlySQLValidationError(
            "Multiple SQL statements are not allowed in Read-Only SQL Lab."
        )

    # Strip SQL line comments for keyword inspection
    no_comments = "\n".join(
        line for line in stripped.splitlines() if not line.strip().startswith("--")
    ).strip()
    if not no_comments:
        raise ReadOnlySQLValidationError("SQL query contains only comments.")

    first_word = no_comments.split()[0].upper()
    if first_word not in {"SELECT", "WITH", "PRAGMA"}:
        raise ReadOnlySQLValidationError(
            f"Only read-only SELECT, WITH, or PRAGMA statements are allowed (got {first_word!r})."
        )

    forbidden = FORBIDDEN_SQL_KEYWORDS.search(no_comments)
    if forbidden:
        raise ReadOnlySQLValidationError(
            f"Forbidden keyword {forbidden.group(1).upper()!r} detected in Read-Only SQL Lab."
        )

    return stripped


def execute_readonly_sql(
    sql: str,
    params: tuple[Any, ...] = (),
    db_path: Path = DEFAULT_SQLITE_DB_PATH,
) -> pd.DataFrame:
    """
    Execute a validated read-only SQL query against SQLite opened with ?mode=ro.
    """
    clean_sql = validate_readonly_query(sql)
    conn = get_sqlite_connection(db_path=db_path, read_only=True)
    try:
        cursor = conn.execute(clean_sql, params)
        rows = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        return pd.DataFrame([tuple(r) for r in rows], columns=columns)
    except sqlite3.Error as exc:
        raise SQLiteDatabaseError(f"Read-only query execution failed: {exc}") from exc
    finally:
        conn.close()


def check_sqlite_health(db_path: Path = DEFAULT_SQLITE_DB_PATH) -> dict[str, Any]:
    """Return non-intrusive health status and table counts for System Monitoring."""
    if not db_path.exists():
        return {"healthy": False, "db_path": str(db_path), "error": "Database file missing."}
    try:
        conn = get_sqlite_connection(db_path=db_path, read_only=True)
        try:
            ver = conn.execute("SELECT sqlite_version()").fetchone()[0]
            counts = {}
            for tbl in (
                "dataset_versions",
                "student_records",
                "import_history",
                "analytics_metadata",
                "model_metadata",
                "audit_events",
            ):
                row = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()
                counts[tbl] = int(row[0])
            return {
                "healthy": True,
                "sqlite_version": ver,
                "db_path": str(db_path),
                "size_bytes": db_path.stat().st_size,
                "table_counts": counts,
            }
        finally:
            conn.close()
    except Exception as exc:
        return {"healthy": False, "db_path": str(db_path), "error": str(exc)}
