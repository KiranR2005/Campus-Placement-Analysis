"""
Database and table creation module for Project 1: Campus Placement Data Analytics.

Executes database/schema.sql to create campus_placement_db and the
student_placements table using environment-configured MySQL credentials.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.database.connection import (
    PROJECT_ROOT,
    DatabaseError,
    MySQLConfig,
    db_connection_context,
    load_db_config,
)


SCHEMA_SQL_PATH = PROJECT_ROOT / "database" / "schema.sql"
TARGET_TABLE_NAME = "student_placements"


def parse_sql_statements(sql_text: str) -> list[str]:
    """Split SQL text into individual executable statements, stripping comments."""
    cleaned_lines: list[str] = []
    for line in sql_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("--") or not stripped:
            continue
        cleaned_lines.append(line)

    joined = "\n".join(cleaned_lines)
    return [stmt.strip() for stmt in joined.split(";") if stmt.strip()]


def create_database_and_tables(
    schema_path: Path = SCHEMA_SQL_PATH,
    config: MySQLConfig | None = None,
) -> dict[str, Any]:
    """Create the MySQL database and tables defined in schema.sql."""
    if not schema_path.exists():
        raise FileNotFoundError(f"Schema file not found: {schema_path}")

    cfg = config if config is not None else load_db_config()
    statements = parse_sql_statements(schema_path.read_text(encoding="utf-8"))
    if not statements:
        raise ValueError(f"No SQL statements found in schema file: {schema_path}")

    with db_connection_context(config=cfg, include_database=False) as conn:
        cursor = conn.cursor()
        try:
            for stmt in statements:
                # Substitute target database name if configured differently in .env
                upper_stmt = stmt.upper()
                if upper_stmt.startswith("CREATE DATABASE") or upper_stmt.startswith("USE "):
                    stmt = stmt.replace("campus_placement_db", cfg.database)
                cursor.execute(stmt)
            conn.commit()

            cursor.execute(f"DESCRIBE {TARGET_TABLE_NAME}")
            described_columns = [row[0] for row in cursor.fetchall()]
        finally:
            cursor.close()

    return {
        "database": cfg.database,
        "table": TARGET_TABLE_NAME,
        "statements_executed": len(statements),
        "columns": described_columns,
    }


def main() -> None:
    """CLI entry point for creating the MySQL database and tables."""
    try:
        result = create_database_and_tables()
    except DatabaseError as exc:
        print(f"[ERROR] {exc}")
        raise SystemExit(1) from exc

    print("=" * 72)
    print("MYSQL DATABASE & TABLE CREATION")
    print("=" * 72)
    print(f"Database: {result['database']}")
    print(f"Table: {result['table']}")
    print(f"Statements executed: {result['statements_executed']}")
    print(f"Columns verified ({len(result['columns'])}): {result['columns']}")


if __name__ == "__main__":
    main()
