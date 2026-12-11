"""
Dataset management: CSV upload parsing, column mapping, validation, versioning,
comparison, replacement, and rollback (Phase 3).
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pandas as pd

from database.repositories.student_repository import (
    get_import_history,
    import_dataset_version,
    list_dataset_versions,
    rollback_to_version,
)
from database.sqlite_connection import DEFAULT_SQLITE_DB_PATH, execute_readonly_sql
from src.data_management.dataset_generator import REQUIRED_21_COLUMNS
from src.data_management.quality import assess_data_quality


COLUMN_SYNONYMS: dict[str, list[str]] = {
    "student_id": ["student_id", "id", "roll_no", "sl_no", "stu_id"],
    "gender": ["gender", "sex"],
    "branch": ["branch", "department", "degree_t", "stream"],
    "college_tier": ["college_tier", "tier", "institute_tier"],
    "cgpa": ["cgpa", "gpa", "degree_p"],
    "ssc_p": ["ssc_p", "10th_pct", "ssc_percentage"],
    "hsc_p": ["hsc_p", "12th_pct", "hsc_percentage"],
    "coding_score": ["coding_score", "coding", "programming_score"],
    "communication_score": ["communication_score", "communication", "comm_score"],
    "aptitude_score": ["aptitude_score", "aptitude", "etest_p"],
    "resume_score": ["resume_score", "resume"],
    "backlogs": ["backlogs", "arrears", "active_backlogs"],
    "internships": ["internships", "internship_count", "workex"],
    "projects": ["projects", "project_count"],
    "skills": ["skills", "technical_skills", "skill_set"],
    "target_role": ["target_role", "role", "job_role", "specialisation"],
    "placement_status": ["placement_status", "status", "placed"],
    "company_type": ["company_type", "employer_type"],
    "company_name": ["company_name", "company", "recruiter"],
    "salary_lpa": ["salary_lpa", "salary", "ctc_lpa", "package"],
    "cohort_year": ["cohort_year", "year", "batch", "grad_year"],
}


def parse_uploaded_csv(file_bytes: bytes, max_mb: int = 25) -> pd.DataFrame:
    """Safely parse uploaded CSV bytes with size guardrails."""
    if not file_bytes:
        raise ValueError("Uploaded CSV file is empty.")
    if len(file_bytes) > max_mb * 1024 * 1024:
        raise ValueError(f"Uploaded file exceeds maximum allowed size of {max_mb} MB.")
    try:
        return pd.read_csv(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV file: {exc}") from exc


def auto_detect_column_mapping(df: pd.DataFrame) -> dict[str, str | None]:
    """Automatically map uploaded column names to the 21 canonical schema fields."""
    lower_lookup = {str(col).strip().lower(): str(col) for col in df.columns}
    mapping: dict[str, str | None] = {}
    for target_col in REQUIRED_21_COLUMNS:
        matched: str | None = None
        for alias in COLUMN_SYNONYMS.get(target_col, [target_col]):
            if alias.lower() in lower_lookup:
                matched = lower_lookup[alias.lower()]
                break
        mapping[target_col] = matched
    return mapping


def detect_column_types(df: pd.DataFrame) -> pd.DataFrame:
    """Inspect column data types, nulls, and sample values."""
    rows = []
    for col in df.columns:
        non_null = df[col].dropna()
        sample = str(non_null.iloc[0]) if not non_null.empty else "NULL"
        rows.append(
            {
                "column": str(col),
                "detected_dtype": str(df[col].dtype),
                "non_null_count": int(non_null.shape[0]),
                "null_count": int(df[col].isna().sum()),
                "sample_value": sample[:50],
            }
        )
    return pd.DataFrame(rows)


def apply_column_mapping(
    df: pd.DataFrame,
    mapping: dict[str, str | None],
) -> pd.DataFrame:
    """Rename/reorder an uploaded DataFrame according to a verified column mapping."""
    missing_targets = [c for c in REQUIRED_21_COLUMNS if not mapping.get(c)]
    if missing_targets:
        raise ValueError(f"Missing column mapping for required field(s): {missing_targets}")

    selected_sources = [str(mapping[c]) for c in REQUIRED_21_COLUMNS]
    if len(set(selected_sources)) != len(selected_sources):
        raise ValueError("Duplicate source column assigned to multiple target fields.")

    mapped_df = df[selected_sources].copy()
    mapped_df.columns = REQUIRED_21_COLUMNS

    # Normalize placement_status if uploaded as 0/1 or boolean
    if pd.api.types.is_numeric_dtype(mapped_df["placement_status"]):
        mapped_df["placement_status"] = mapped_df["placement_status"].map(
            {1: "Placed", 0: "Not Placed"}
        )
    else:
        mapped_df["placement_status"] = mapped_df["placement_status"].astype(str).str.strip()

    for num_col in (
        "cgpa",
        "ssc_p",
        "hsc_p",
        "coding_score",
        "communication_score",
        "aptitude_score",
        "resume_score",
        "salary_lpa",
    ):
        mapped_df[num_col] = pd.to_numeric(mapped_df[num_col], errors="coerce")

    for int_col in ("backlogs", "internships", "projects", "cohort_year"):
        mapped_df[int_col] = pd.to_numeric(mapped_df[int_col], errors="coerce").fillna(0).astype(int)

    return mapped_df


def validate_and_import_mapped_dataset(
    mapped_df: pd.DataFrame,
    version_label: str,
    source_name: str,
    is_synthetic: bool = False,
    notes: str = "",
    activate: bool = True,
    db_path: Path = DEFAULT_SQLITE_DB_PATH,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run data quality assessment, block critical schema errors, and import into SQLite."""
    quality = assess_data_quality(mapped_df)
    if quality["critical_errors"]:
        raise ValueError(
            "Dataset validation failed before import:\n  - "
            + "\n  - ".join(quality["critical_errors"])
        )

    import_res = import_dataset_version(
        df=mapped_df,
        version_label=version_label,
        source_name=source_name,
        is_synthetic=is_synthetic,
        quality_score=quality["quality_score"],
        notes=notes,
        activate=activate,
        db_path=db_path,
    )
    return import_res, quality


def compare_dataset_versions(
    version_id_a: int,
    version_id_b: int,
    db_path: Path = DEFAULT_SQLITE_DB_PATH,
) -> pd.DataFrame:
    """Compare summary metrics between two stored dataset versions."""
    versions = list_dataset_versions(db_path=db_path)
    if versions.empty:
        return pd.DataFrame()

    rows = []
    for vid in (int(version_id_a), int(version_id_b)):
        df_v = execute_readonly_sql(
            """
            SELECT COUNT(*) AS total_rows,
                   SUM(CASE WHEN placement_status = 'Placed' THEN 1 ELSE 0 END) AS placed_rows,
                   ROUND(AVG(cgpa), 2) AS avg_cgpa,
                   ROUND(AVG(coding_score), 2) AS avg_coding,
                   ROUND(AVG(salary_lpa), 2) AS avg_placed_salary_lpa
            FROM student_records
            WHERE version_id = ?
            """,
            params=(vid,),
            db_path=db_path,
        )
        meta_row = versions.loc[versions["version_id"] == vid]
        label = meta_row.iloc[0]["version_label"] if not meta_row.empty else str(vid)
        qscore = float(meta_row.iloc[0]["quality_score"]) if not meta_row.empty else 0.0
        rec = df_v.iloc[0].to_dict()
        rec["version_id"] = vid
        rec["version_label"] = label
        rec["quality_score"] = qscore
        rows.append(rec)

    return pd.DataFrame(rows)


__all__ = [
    "apply_column_mapping",
    "auto_detect_column_mapping",
    "compare_dataset_versions",
    "detect_column_types",
    "get_import_history",
    "list_dataset_versions",
    "parse_uploaded_csv",
    "rollback_to_version",
    "validate_and_import_mapped_dataset",
]
