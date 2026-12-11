"""
Dataset upload cache, preview, column mapping, import, and quality service layer.
"""

from __future__ import annotations

import uuid
from typing import Any

import pandas as pd

from backend.app.dependencies.services import df_to_json_records, get_active_df, get_student_search_engine
from database.repositories.student_repository import (
    get_import_history,
    list_dataset_versions,
    rollback_to_version,
)
from src.data_management.dataset_generator import REQUIRED_21_COLUMNS
from src.data_management.manager import (
    apply_column_mapping,
    auto_detect_column_mapping,
    detect_column_types,
    parse_uploaded_csv,
    validate_and_import_mapped_dataset,
)
from src.data_management.quality import assess_data_quality


_UPLOAD_STORE: dict[str, dict[str, Any]] = {}


def handle_csv_upload(filename: str, file_bytes: bytes) -> dict[str, Any]:
    """Parse uploaded CSV, cache DataFrame for mapping preview/import, and return metadata."""
    df = parse_uploaded_csv(file_bytes)
    upload_id = str(uuid.uuid4())
    # Keep cache bounded
    if len(_UPLOAD_STORE) > 15:
        oldest_key = next(iter(_UPLOAD_STORE))
        _UPLOAD_STORE.pop(oldest_key, None)

    _UPLOAD_STORE[upload_id] = {"filename": filename, "df": df}
    return {
        "upload_id": upload_id,
        "filename": filename,
        "row_count": int(df.shape[0]),
        "column_count": int(df.shape[1]),
        "columns": [str(c) for c in df.columns],
        "required_fields": REQUIRED_21_COLUMNS,
        "auto_mapping": auto_detect_column_mapping(df),
        "column_types": df_to_json_records(detect_column_types(df)),
        "preview_rows": df_to_json_records(df.head(15)),
    }


def _get_uploaded_entry(upload_id: str) -> dict[str, Any]:
    if upload_id not in _UPLOAD_STORE:
        raise KeyError(f"Upload session {upload_id!r} not found or expired. Please re-upload the CSV.")
    return _UPLOAD_STORE[upload_id]


def preview_mapped_upload(upload_id: str, mapping: dict[str, str | None]) -> dict[str, Any]:
    """Apply column mapping and return quality assessment without modifying SQLite."""
    entry = _get_uploaded_entry(upload_id)
    mapped_df = apply_column_mapping(entry["df"], mapping)
    q = assess_data_quality(mapped_df)
    return {
        "filename": entry["filename"],
        "row_count": int(mapped_df.shape[0]),
        "column_count": int(mapped_df.shape[1]),
        "quality_score": q["quality_score"],
        "grade": q["grade"],
        "critical_errors": q["critical_errors"],
        "warnings": q["warnings"],
        "iqr_outliers": df_to_json_records(q["iqr_outliers"]),
        "missing_summary": df_to_json_records(q["missing_summary"]),
        "preview_rows": df_to_json_records(mapped_df.head(15)),
    }


def import_mapped_upload(
    upload_id: str,
    mapping: dict[str, str | None],
    version_label: str,
    is_synthetic: bool = False,
    notes: str = "",
) -> dict[str, Any]:
    """Validate, import into SQLite as a new active version, and rebuild student search index."""
    entry = _get_uploaded_entry(upload_id)
    mapped_df = apply_column_mapping(entry["df"], mapping)
    imp_res, q = validate_and_import_mapped_dataset(
        mapped_df=mapped_df,
        version_label=version_label.strip(),
        source_name=entry["filename"],
        is_synthetic=is_synthetic,
        notes=notes,
        activate=True,
    )
    get_student_search_engine(force_rebuild=True)
    return {
        "import_result": imp_res,
        "quality_score": q["quality_score"],
        "grade": q["grade"],
        "warnings": q["warnings"],
    }


def get_dataset_history_payload() -> dict[str, Any]:
    """Return all SQLite dataset versions and import history logs."""
    return {
        "versions": df_to_json_records(list_dataset_versions()),
        "import_history": df_to_json_records(get_import_history()),
    }


def get_active_quality_payload() -> dict[str, Any]:
    """Run rule-based quality assessment and IQR outlier review on active SQLite dataset."""
    df = get_active_df()
    q = assess_data_quality(df)
    return {
        "quality_score": q["quality_score"],
        "grade": q["grade"],
        "row_count": q["row_count"],
        "column_count": q["column_count"],
        "duplicate_rows": q["duplicate_rows"],
        "duplicate_ids": q["duplicate_ids"],
        "unexpected_nulls": q["unexpected_nulls"],
        "range_violations": q["range_violations"],
        "categorical_violations": q["categorical_violations"],
        "missing_skills": q["missing_skills"],
        "total_iqr_outliers": q["total_iqr_outliers"],
        "critical_errors": q["critical_errors"],
        "warnings": q["warnings"],
        "missing_summary": df_to_json_records(q["missing_summary"]),
        "iqr_outliers": df_to_json_records(q["iqr_outliers"]),
    }


def activate_dataset_version(version_id: int) -> dict[str, Any]:
    """Switch active SQLite dataset version and refresh student search index."""
    res = rollback_to_version(version_id)
    get_student_search_engine(force_rebuild=True)
    return res
