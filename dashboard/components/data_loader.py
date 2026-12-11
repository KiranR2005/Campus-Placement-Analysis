"""
Data, MySQL, and model-metadata loading helpers for the Streamlit dashboard.

Uses the cleaned CSV (data/processed/cleaned_placement_data.csv) as the
reliable default source, and optionally loads records/queries from MySQL via
src/database and src/analytics/sql_analytics when MySQL is configured and
available. Never fabricates metrics or masks database unavailability.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.analytics.eda import (
    CLEANED_CSV_PATH,
    get_placement_distribution,
    get_salary_analysis_placed,
    load_cleaned_data,
)
from src.analytics.sql_analytics import execute_sql_query, run_all_sql_analytics
from src.database.connection import DatabaseError, test_connection
from src.ml.evaluate_models import METADATA_PATH
from src.preprocessing.validation import (
    CLEANED_COLUMNS,
    assert_valid_report,
    validate_cleaned_dataframe,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DashboardDataContext:
    """Loaded analytical dataset, source metadata, and optional SQL results."""

    df: pd.DataFrame
    data_source: str
    mysql_available: bool
    mysql_status_message: str
    sql_results: dict[str, pd.DataFrame] | None


def check_mysql_availability() -> tuple[bool, str]:
    """Safely check whether MySQL driver, .env config, and server are reachable."""
    try:
        return test_connection(include_database=True)
    except Exception as exc:
        return False, str(exc)


def _load_dataframe_from_mysql() -> pd.DataFrame:
    """Fetch the 14 analytical columns from MySQL student_placements table."""
    cols_sql = ", ".join(CLEANED_COLUMNS)
    df = execute_sql_query(f"SELECT {cols_sql} FROM student_placements ORDER BY student_id ASC")
    for num_col in ("ssc_p", "hsc_p", "degree_p", "etest_p", "mba_p", "salary"):
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce").astype("float64")
    report = validate_cleaned_dataframe(df, expected_rows=len(df))
    assert_valid_report(report, stage="Dashboard MySQL dataset")
    return df


def load_dashboard_data(
    prefer_mysql: bool = False,
    csv_path: Path = CLEANED_CSV_PATH,
) -> DashboardDataContext:
    """
    Load dashboard data cleanly from MySQL (if requested and available) or
    fall back gracefully to the validated cleaned CSV dataset.
    """
    mysql_ok, mysql_msg = check_mysql_availability()
    sql_results: dict[str, pd.DataFrame] | None = None

    if prefer_mysql and mysql_ok:
        try:
            df = _load_dataframe_from_mysql()
            sql_results = run_all_sql_analytics()
            return DashboardDataContext(
                df=df,
                data_source="MySQL (campus_placement_db)",
                mysql_available=True,
                mysql_status_message=mysql_msg,
                sql_results=sql_results,
            )
        except (DatabaseError, Exception) as exc:
            mysql_ok = False
            mysql_msg = f"MySQL query fallback to CSV: {exc}"

    df = load_cleaned_data(csv_path)
    return DashboardDataContext(
        df=df,
        data_source="Cleaned CSV (data/processed/cleaned_placement_data.csv)",
        mysql_available=mysql_ok,
        mysql_status_message=mysql_msg,
        sql_results=sql_results,
    )


def compute_overview_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core KPI summary metrics reusing src/analytics/eda.py."""
    dist_df = get_placement_distribution(df)
    counts = dict(zip(dist_df["status"], dist_df["count"]))
    pcts = dict(zip(dist_df["status"], dist_df["percentage"]))

    total = int(len(df))
    placed = int(counts.get("Placed", 0))
    not_placed = int(counts.get("Not Placed", 0))
    placement_rate = float(pcts.get("Placed", 0.0))

    salary_summary = get_salary_analysis_placed(df)["summary"] if placed > 0 else {}

    return {
        "total_students": total,
        "placed_students": placed,
        "not_placed_students": not_placed,
        "placement_percentage": round(placement_rate, 2),
        "salary_summary": salary_summary,
    }


def load_model_metadata(metadata_path: Path = METADATA_PATH) -> dict[str, Any]:
    """Load persisted ML evaluation metadata produced by evaluate_models.py."""
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Model evaluation metadata not found at {metadata_path}. "
            "Run python -m src.ml.evaluate_models first."
        )
    return json.loads(metadata_path.read_text(encoding="utf-8"))
