"""
Read-Only SQL Lab endpoint rejecting mutating and PRAGMA statements.
"""

from __future__ import annotations

import re
import time

from fastapi import APIRouter, HTTPException

from backend.app.dependencies.services import df_to_json_records
from backend.app.schemas.models import SQLExecuteRequest
from database.repositories.student_repository import log_audit_event
from database.sqlite_connection import ReadOnlySQLValidationError, execute_readonly_sql

router = APIRouter(prefix="/api/sql", tags=["sql_lab"])

SQL_LAB_FORBIDDEN_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX)\b",
    flags=re.IGNORECASE,
)


@router.get("/presets")
def get_sql_presets() -> dict:
    """Return preset analytical queries for the SQL Lab UI."""
    return {
        "presets": [
            {
                "id": "top_companies",
                "label": "Top Companies",
                "sql": (
                    "SELECT company_name, company_type, COUNT(*) AS hires, "
                    "ROUND(AVG(salary_lpa), 2) AS avg_lpa, ROUND(MAX(salary_lpa), 2) AS max_lpa "
                    "FROM student_records WHERE placement_status = 'Placed' AND company_name IS NOT NULL "
                    "GROUP BY company_name, company_type ORDER BY hires DESC, avg_lpa DESC LIMIT 20"
                ),
            },
            {
                "id": "branch_tier",
                "label": "Branch × Tier",
                "sql": (
                    "SELECT branch, college_tier, COUNT(*) AS total_students, "
                    "SUM(CASE WHEN placement_status = 'Placed' THEN 1 ELSE 0 END) AS placed_count, "
                    "ROUND(AVG(CASE WHEN placement_status = 'Placed' THEN 100.0 ELSE 0.0 END), 2) AS placement_rate_pct, "
                    "ROUND(AVG(salary_lpa), 2) AS avg_salary_lpa "
                    "FROM student_records GROUP BY branch, college_tier ORDER BY branch, college_tier"
                ),
            },
            {
                "id": "top_packages",
                "label": "Top Packages (LPA)",
                "sql": (
                    "SELECT student_id, branch, college_tier, cgpa, coding_score, target_role, "
                    "company_name, salary_lpa FROM student_records "
                    "WHERE placement_status = 'Placed' AND salary_lpa IS NOT NULL "
                    "ORDER BY salary_lpa DESC LIMIT 25"
                ),
            },
        ]
    }


@router.post("/execute")
def execute_sql_query(payload: SQLExecuteRequest) -> dict:
    """Execute a strictly validated read-only SELECT / WITH query against SQLite."""
    sql = payload.sql.strip()
    if SQL_LAB_FORBIDDEN_PATTERN.search(sql):
        log_audit_event("sql_lab", "blocked_sql", {"reason": "forbidden_keyword"}, status="BLOCKED")
        raise HTTPException(
            status_code=400,
            detail=(
                "Blocked: Read-Only SQL Lab rejects mutating or schema/pragma commands "
                "(INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, ATTACH, DETACH, PRAGMA)."
            ),
        )

    t0 = time.perf_counter()
    try:
        df = execute_readonly_sql(sql)
    except ReadOnlySQLValidationError as exc:
        log_audit_event("sql_lab", "validation_rejected", {"error": str(exc)}, status="BLOCKED")
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        log_audit_event("sql_lab", "sql_execution_error", {"error": str(exc)}, status="ERROR")
        raise HTTPException(status_code=400, detail=f"SQL execution failed: {exc}") from exc

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    log_audit_event("sql_lab", "execute_readonly_sql", {"rows": len(df), "ms": elapsed_ms}, status="SUCCESS")
    return {
        "columns": [str(c) for c in df.columns],
        "row_count": int(len(df)),
        "execution_time_ms": elapsed_ms,
        "rows": df_to_json_records(df.head(500)),
        "truncated_to_500": len(df) > 500,
    }
