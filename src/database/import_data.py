"""
Data import module for Project 1: Campus Placement Data Analytics.

Reads data/processed/cleaned_placement_data.csv, validates it, converts NaN
salaries to SQL NULL (None), and inserts records idempotently into MySQL using
parameterized SQL queries inside a transaction.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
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
from src.preprocessing.validation import (
    CLEANED_COLUMNS,
    SALARY_COLUMN,
    assert_valid_report,
    validate_cleaned_dataframe,
)


CLEANED_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_placement_data.csv"
TARGET_TABLE_NAME = "student_placements"

INSERT_COLUMNS: list[str] = CLEANED_COLUMNS + ["record_hash"]
INSERT_SQL = (
    f"INSERT IGNORE INTO {TARGET_TABLE_NAME} "
    f"({', '.join(INSERT_COLUMNS)}) "
    f"VALUES ({', '.join(['%s'] * len(INSERT_COLUMNS))})"
)


@dataclass(frozen=True)
class ImportSummary:
    """Verification summary returned after importing cleaned CSV into MySQL."""

    csv_path: Path
    database: str
    table: str
    csv_row_count: int
    rows_attempted: int
    rows_inserted: int
    duplicates_skipped: int
    db_total_records: int
    db_placed_count: int
    db_not_placed_count: int
    db_null_salary_count: int


def compute_record_hash(row: pd.Series) -> str:
    """Compute a deterministic SHA-256 hash over canonical cleaned row values."""
    parts: list[str] = []
    for col in CLEANED_COLUMNS:
        val = row[col]
        if pd.isna(val):
            parts.append("NULL")
        elif isinstance(val, float):
            parts.append(f"{val:.2f}")
        else:
            parts.append(str(val).strip())
    canonical = "|".join(parts)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def prepare_insert_rows(df: pd.DataFrame) -> list[tuple[Any, ...]]:
    """
    Convert cleaned DataFrame rows into parameterized SQL tuples.

    Preserves NaN salary values strictly as Python None (SQL NULL).
    """
    rows: list[tuple[Any, ...]] = []
    for _, row in df.iterrows():
        values: list[Any] = []
        for col in CLEANED_COLUMNS:
            val = row[col]
            if col == SALARY_COLUMN and pd.isna(val):
                values.append(None)
            elif isinstance(val, (float,)):
                values.append(round(float(val), 2))
            else:
                values.append(str(val).strip())
        values.append(compute_record_hash(row))
        rows.append(tuple(values))
    return rows


def import_cleaned_data(
    csv_path: Path = CLEANED_CSV_PATH,
    config: MySQLConfig | None = None,
) -> ImportSummary:
    """Load cleaned CSV and import records safely into MySQL within a transaction."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    validation_report = validate_cleaned_dataframe(df, expected_rows=len(df))
    assert_valid_report(validation_report, stage="Pre-import cleaned CSV")

    rows_to_insert = prepare_insert_rows(df)
    cfg = config if config is not None else load_db_config()

    with db_connection_context(config=cfg, include_database=True) as conn:
        cursor = conn.cursor()
        try:
            conn.start_transaction()
            cursor.execute(f"SELECT COUNT(*) FROM {TARGET_TABLE_NAME}")
            before_count = int(cursor.fetchone()[0])

            cursor.executemany(INSERT_SQL, rows_to_insert)
            conn.commit()

            cursor.execute(
                f"""
                SELECT
                    COUNT(*) AS total_records,
                    SUM(CASE WHEN status = 'Placed' THEN 1 ELSE 0 END) AS placed_count,
                    SUM(CASE WHEN status = 'Not Placed' THEN 1 ELSE 0 END) AS not_placed_count,
                    SUM(CASE WHEN salary IS NULL THEN 1 ELSE 0 END) AS null_salary_count
                FROM {TARGET_TABLE_NAME}
                """
            )
            stats_row = cursor.fetchone()
        except Exception:
            conn.rollback()
            raise
        finally:
            cursor.close()

    total_records = int(stats_row[0] or 0)
    placed_count = int(stats_row[1] or 0)
    not_placed_count = int(stats_row[2] or 0)
    null_salary_count = int(stats_row[3] or 0)
    rows_inserted = total_records - before_count
    duplicates_skipped = len(rows_to_insert) - rows_inserted

    return ImportSummary(
        csv_path=csv_path,
        database=cfg.database,
        table=TARGET_TABLE_NAME,
        csv_row_count=len(df),
        rows_attempted=len(rows_to_insert),
        rows_inserted=rows_inserted,
        duplicates_skipped=duplicates_skipped,
        db_total_records=total_records,
        db_placed_count=placed_count,
        db_not_placed_count=not_placed_count,
        db_null_salary_count=null_salary_count,
    )


def main() -> None:
    """CLI entry point for importing cleaned placement records into MySQL."""
    try:
        summary = import_cleaned_data()
    except DatabaseError as exc:
        print(f"[ERROR] {exc}")
        raise SystemExit(1) from exc

    print("=" * 72)
    print("MYSQL DATA IMPORT SUMMARY")
    print("=" * 72)
    print(f"Source CSV: {summary.csv_path} ({summary.csv_row_count} rows)")
    print(f"Target: {summary.database}.{summary.table}")
    print(f"Rows attempted: {summary.rows_attempted}")
    print(f"Rows newly inserted: {summary.rows_inserted}")
    print(f"Duplicates safely skipped: {summary.duplicates_skipped}")
    print(f"Database total records: {summary.db_total_records}")
    print(f"Placed count: {summary.db_placed_count}")
    print(f"Not Placed count: {summary.db_not_placed_count}")
    print(f"NULL salary count: {summary.db_null_salary_count}")


if __name__ == "__main__":
    main()
