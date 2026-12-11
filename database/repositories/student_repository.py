"""
Repository module for versioned student records, import history, metadata, and audit logs.

All SQL operations use parameterized queries and explicit transactions.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from database.sqlite_connection import (
    DEFAULT_SQLITE_DB_PATH,
    initialize_sqlite_database,
    sqlite_transaction,
    execute_readonly_sql,
)
from src.data_management.dataset_generator import REQUIRED_21_COLUMNS, SYNTHETIC_CSV_PATH


INSERT_STUDENT_SQL = """
INSERT OR IGNORE INTO student_records (
    version_id, student_id, gender, branch, college_tier, cgpa, ssc_p, hsc_p,
    coding_score, communication_score, aptitude_score, resume_score, backlogs,
    internships, projects, skills, target_role, placement_status, company_type,
    company_name, salary_lpa, cohort_year, record_hash
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def compute_row_hash(row: pd.Series) -> str:
    """Compute canonical SHA-256 hash over the 21 student record fields."""
    parts: list[str] = []
    for col in REQUIRED_21_COLUMNS:
        val = row[col]
        if pd.isna(val):
            parts.append("NULL")
        elif isinstance(val, float):
            parts.append(f"{val:.4f}")
        else:
            parts.append(str(val).strip())
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def _prepare_sqlite_rows(df: pd.DataFrame, version_id: int) -> list[tuple[Any, ...]]:
    rows: list[tuple[Any, ...]] = []
    for _, row in df.iterrows():
        c_type = None if pd.isna(row["company_type"]) else str(row["company_type"]).strip()
        c_name = None if pd.isna(row["company_name"]) else str(row["company_name"]).strip()
        sal = None if pd.isna(row["salary_lpa"]) else round(float(row["salary_lpa"]), 2)
        rows.append(
            (
                int(version_id),
                str(row["student_id"]).strip(),
                str(row["gender"]).strip(),
                str(row["branch"]).strip(),
                str(row["college_tier"]).strip(),
                round(float(row["cgpa"]), 2),
                round(float(row["ssc_p"]), 2),
                round(float(row["hsc_p"]), 2),
                round(float(row["coding_score"]), 2),
                round(float(row["communication_score"]), 2),
                round(float(row["aptitude_score"]), 2),
                round(float(row["resume_score"]), 2),
                int(row["backlogs"]),
                int(row["internships"]),
                int(row["projects"]),
                str(row["skills"]).strip(),
                str(row["target_role"]).strip(),
                str(row["placement_status"]).strip(),
                c_type,
                c_name,
                sal,
                int(row["cohort_year"]),
                compute_row_hash(row),
            )
        )
    return rows


def log_audit_event(
    category: str,
    action: str,
    details: dict[str, Any] | None = None,
    status: str = "INFO",
    db_path: Path = DEFAULT_SQLITE_DB_PATH,
) -> None:
    """Persist an audit log entry safely without secrets."""
    payload = json.dumps(details or {}, default=str)
    with sqlite_transaction(db_path=db_path) as conn:
        conn.execute(
            "INSERT INTO audit_events (category, action, status, details_json) VALUES (?, ?, ?, ?)",
            (str(category), str(action), str(status), payload),
        )


def import_dataset_version(
    df: pd.DataFrame,
    version_label: str,
    source_name: str,
    is_synthetic: bool,
    quality_score: float = 100.0,
    notes: str = "",
    activate: bool = True,
    db_path: Path = DEFAULT_SQLITE_DB_PATH,
) -> dict[str, Any]:
    """
    Import a validated 21-column DataFrame into SQLite as a tracked dataset version.

    Duplicate imports with the same version_label or duplicate rows are handled safely.
    """
    missing = [c for c in REQUIRED_21_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Cannot import dataset; missing columns: {missing}")

    initialize_sqlite_database(db_path=db_path)
    df_ordered = df[REQUIRED_21_COLUMNS].copy()
    file_hash = hashlib.sha256(df_ordered.to_csv(index=False).encode("utf-8")).hexdigest()

    with sqlite_transaction(db_path=db_path) as conn:
        existing = conn.execute(
            "SELECT version_id FROM dataset_versions WHERE version_label = ?",
            (version_label,),
        ).fetchone()

        if existing is not None:
            version_id = int(existing["version_id"])
        else:
            if activate:
                conn.execute("UPDATE dataset_versions SET is_active = 0")
            cur = conn.execute(
                """
                INSERT INTO dataset_versions (
                    version_label, source_name, is_synthetic, row_count, column_count,
                    quality_score, file_hash, is_active, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    version_label,
                    source_name,
                    1 if is_synthetic else 0,
                    int(len(df_ordered)),
                    int(df_ordered.shape[1]),
                    round(float(quality_score), 2),
                    file_hash,
                    1 if activate else 0,
                    notes,
                ),
            )
            version_id = int(cur.lastrowid)

        before_cnt = int(
            conn.execute(
                "SELECT COUNT(*) FROM student_records WHERE version_id = ?",
                (version_id,),
            ).fetchone()[0]
        )
        rows = _prepare_sqlite_rows(df_ordered, version_id=version_id)
        conn.executemany(INSERT_STUDENT_SQL, rows)
        after_cnt = int(
            conn.execute(
                "SELECT COUNT(*) FROM student_records WHERE version_id = ?",
                (version_id,),
            ).fetchone()[0]
        )

        inserted = after_cnt - before_cnt
        skipped = len(rows) - inserted
        conn.execute(
            """
            INSERT INTO import_history (
                version_id, source_filename, rows_attempted, rows_inserted,
                duplicates_skipped, status, details
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                version_id,
                source_name,
                len(rows),
                inserted,
                skipped,
                "SUCCESS",
                f"Version {version_label} (active={activate})",
            ),
        )
        conn.execute(
            "INSERT INTO analytics_metadata (version_id, metric_name, metric_value_json) VALUES (?, ?, ?)",
            (
                version_id,
                "cohort_summary",
                json.dumps(
                    {
                        "total_records": after_cnt,
                        "placed_count": int((df_ordered["placement_status"] == "Placed").sum()),
                        "not_placed_count": int((df_ordered["placement_status"] == "Not Placed").sum()),
                    }
                ),
            ),
        )
        conn.execute(
            "INSERT INTO audit_events (category, action, status, details_json) VALUES (?, ?, ?, ?)",
            (
                "database",
                "import_dataset_version",
                "SUCCESS",
                json.dumps(
                    {
                        "version_id": version_id,
                        "version_label": version_label,
                        "rows_inserted": inserted,
                        "duplicates_skipped": skipped,
                    }
                ),
            ),
        )

    return {
        "version_id": version_id,
        "version_label": version_label,
        "rows_attempted": len(rows),
        "rows_inserted": inserted,
        "duplicates_skipped": skipped,
        "total_in_version": after_cnt,
    }


def get_active_version_id(db_path: Path = DEFAULT_SQLITE_DB_PATH) -> int | None:
    """Return the currently active dataset version_id, or latest version_id."""
    if not db_path.exists():
        return None
    df = execute_readonly_sql(
        "SELECT version_id FROM dataset_versions ORDER BY is_active DESC, version_id DESC LIMIT 1",
        db_path=db_path,
    )
    if df.empty:
        return None
    return int(df.iloc[0]["version_id"])


def get_active_students_df(db_path: Path = DEFAULT_SQLITE_DB_PATH) -> pd.DataFrame:
    """Load the active dataset version from SQLite via read-only query."""
    vid = get_active_version_id(db_path=db_path)
    if vid is None:
        return pd.DataFrame(columns=REQUIRED_21_COLUMNS)
    cols = ", ".join(REQUIRED_21_COLUMNS)
    return execute_readonly_sql(
        f"SELECT {cols} FROM student_records WHERE version_id = ? ORDER BY student_id ASC",
        params=(vid,),
        db_path=db_path,
    )


def list_dataset_versions(db_path: Path = DEFAULT_SQLITE_DB_PATH) -> pd.DataFrame:
    """Return all dataset versions ordered newest first."""
    if not db_path.exists():
        return pd.DataFrame()
    return execute_readonly_sql(
        """
        SELECT version_id, version_label, source_name, is_synthetic, row_count,
               column_count, quality_score, is_active, notes, created_at
        FROM dataset_versions
        ORDER BY version_id DESC
        """,
        db_path=db_path,
    )


def get_import_history(db_path: Path = DEFAULT_SQLITE_DB_PATH) -> pd.DataFrame:
    """Return full import history joined with dataset version labels."""
    if not db_path.exists():
        return pd.DataFrame()
    return execute_readonly_sql(
        """
        SELECT h.import_id, h.version_id, v.version_label, h.source_filename,
               h.rows_attempted, h.rows_inserted, h.duplicates_skipped,
               h.status, h.details, h.imported_at
        FROM import_history h
        JOIN dataset_versions v ON v.version_id = h.version_id
        ORDER BY h.import_id DESC
        """,
        db_path=db_path,
    )


def rollback_to_version(version_id: int, db_path: Path = DEFAULT_SQLITE_DB_PATH) -> dict[str, Any]:
    """Activate a previous dataset version atomically inside a transaction."""
    with sqlite_transaction(db_path=db_path) as conn:
        row = conn.execute(
            "SELECT version_id, version_label, row_count FROM dataset_versions WHERE version_id = ?",
            (int(version_id),),
        ).fetchone()
        if row is None:
            raise ValueError(f"Dataset version_id={version_id} does not exist.")
        conn.execute("UPDATE dataset_versions SET is_active = 0")
        conn.execute("UPDATE dataset_versions SET is_active = 1 WHERE version_id = ?", (int(version_id),))
        conn.execute(
            "INSERT INTO audit_events (category, action, status, details_json) VALUES (?, ?, ?, ?)",
            (
                "dataset",
                "rollback_version",
                "SUCCESS",
                json.dumps({"activated_version_id": int(version_id), "version_label": row["version_label"]}),
            ),
        )
    return {
        "version_id": int(row["version_id"]),
        "version_label": row["version_label"],
        "row_count": int(row["row_count"]),
    }


def delete_dataset_version(version_id: int, db_path: Path = DEFAULT_SQLITE_DB_PATH) -> bool:
    """Delete a non-active dataset version safely."""
    with sqlite_transaction(db_path=db_path) as conn:
        row = conn.execute(
            "SELECT is_active, version_label FROM dataset_versions WHERE version_id = ?",
            (int(version_id),),
        ).fetchone()
        if row is None:
            raise ValueError(f"Dataset version_id={version_id} not found.")
        if int(row["is_active"]) == 1:
            raise ValueError("Cannot delete the currently active dataset version. Roll back first.")
        conn.execute("DELETE FROM dataset_versions WHERE version_id = ?", (int(version_id),))
        conn.execute(
            "INSERT INTO audit_events (category, action, status, details_json) VALUES (?, ?, ?, ?)",
            ("dataset", "delete_version", "SUCCESS", json.dumps({"deleted_version_id": int(version_id)})),
        )
    return True


def seed_initial_synthetic_database(
    csv_path: Path = SYNTHETIC_CSV_PATH,
    db_path: Path = DEFAULT_SQLITE_DB_PATH,
) -> dict[str, Any]:
    """Load the 9,000-row synthetic CSV into SQLite as version v1_synthetic_9000."""
    df = pd.read_csv(csv_path)
    return import_dataset_version(
        df=df,
        version_label="v1_synthetic_9000",
        source_name=csv_path.name,
        is_synthetic=True,
        quality_score=100.0,
        notes="Initial 9,000-record x 21-attribute synthetic dataset matching PDF schema.",
        activate=True,
        db_path=db_path,
    )
