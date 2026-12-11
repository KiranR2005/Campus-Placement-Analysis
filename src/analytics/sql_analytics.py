"""
Python SQL analytics module for Project 1: Campus Placement Data Analytics.

Loads named analytical queries from database/analysis_queries.sql, executes them
against MySQL, and returns Pandas DataFrames for reporting and Streamlit UI.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.database.connection import (
    PROJECT_ROOT,
    DatabaseError,
    MySQLConfig,
    db_connection_context,
    load_db_config,
)


ANALYSIS_QUERIES_PATH = PROJECT_ROOT / "database" / "analysis_queries.sql"
QUERY_MARKER_PATTERN = re.compile(r"^--\s*@name:\s*([a-zA-Z0-9_]+)\s*$")


def load_named_queries(sql_path: Path = ANALYSIS_QUERIES_PATH) -> dict[str, str]:
    """
    Parse `-- @name: <query_name>` blocks from analysis_queries.sql.

    Returns an ordered mapping of query_name -> SQL SELECT statement.
    """
    if not sql_path.exists():
        raise FileNotFoundError(f"SQL analytics file not found: {sql_path}")

    queries: dict[str, str] = {}
    current_name: str | None = None
    buffer: list[str] = []

    for line in sql_path.read_text(encoding="utf-8").splitlines():
        marker = QUERY_MARKER_PATTERN.match(line.strip())
        if marker:
            if current_name is not None:
                sql = "\n".join(buffer).strip().rstrip(";")
                if sql:
                    queries[current_name] = sql
            current_name = marker.group(1)
            buffer = []
            continue

        stripped = line.strip()
        if current_name is not None and not stripped.startswith("--"):
            buffer.append(line)

    if current_name is not None:
        sql = "\n".join(buffer).strip().rstrip(";")
        if sql:
            queries[current_name] = sql

    if not queries:
        raise ValueError(f"No named SQL queries found in {sql_path}")
    return queries


def execute_sql_query(
    sql: str,
    params: tuple[Any, ...] | dict[str, Any] | None = None,
    config: MySQLConfig | None = None,
) -> pd.DataFrame:
    """Execute a parameterized SELECT query against MySQL and return a DataFrame."""
    cfg = config if config is not None else load_db_config()
    with db_connection_context(config=cfg, include_database=True) as conn:
        cursor = conn.cursor()
        try:
            cursor.execute(sql, params or ())
            rows = cursor.fetchall()
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
        finally:
            cursor.close()
    return pd.DataFrame(rows, columns=columns)


def run_named_query(
    query_name: str,
    sql_path: Path = ANALYSIS_QUERIES_PATH,
    config: MySQLConfig | None = None,
) -> pd.DataFrame:
    """Run a single named analytical query from database/analysis_queries.sql."""
    queries = load_named_queries(sql_path)
    if query_name not in queries:
        available = ", ".join(queries.keys())
        raise KeyError(f"Unknown query {query_name!r}. Available: {available}")
    return execute_sql_query(queries[query_name], config=config)


def run_all_sql_analytics(
    sql_path: Path = ANALYSIS_QUERIES_PATH,
    config: MySQLConfig | None = None,
) -> dict[str, pd.DataFrame]:
    """
    Execute all named queries in a single MySQL connection and return
    a dictionary mapping each query name to its result DataFrame.
    """
    queries = load_named_queries(sql_path)
    cfg = config if config is not None else load_db_config()
    results: dict[str, pd.DataFrame] = {}

    with db_connection_context(config=cfg, include_database=True) as conn:
        cursor = conn.cursor()
        try:
            for name, sql in queries.items():
                cursor.execute(sql)
                rows = cursor.fetchall()
                columns = [desc[0] for desc in cursor.description] if cursor.description else []
                results[name] = pd.DataFrame(rows, columns=columns)
        finally:
            cursor.close()

    return results


def main() -> None:
    """CLI entry point for running all SQL analytical queries."""
    try:
        results = run_all_sql_analytics()
    except DatabaseError as exc:
        print(f"[ERROR] {exc}")
        raise SystemExit(1) from exc

    print("=" * 72)
    print("SQL ANALYTICS EXECUTION RESULTS")
    print("=" * 72)
    for name, df in results.items():
        print(f"\n--- {name} ---")
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
