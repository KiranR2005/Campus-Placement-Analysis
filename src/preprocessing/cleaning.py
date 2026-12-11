"""
Data cleaning pipeline for Project 1: Campus Placement Data Analytics.

Loads the raw CSV from data/raw/ read-only, removes the sequential identifier
column (sl_no), standardizes column names and string values, verifies data
quality, preserves NaN salary values for unplaced students, and writes the
cleaned analytical dataset to data/processed/cleaned_placement_data.csv.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.preprocessing.dataset_inspection import PROJECT_ROOT, load_dataset, locate_raw_csv
from src.preprocessing.validation import (
    CATEGORICAL_FEATURES,
    CLEANED_COLUMNS,
    ID_COLUMN,
    NUMERICAL_FEATURES,
    SALARY_COLUMN,
    TARGET_COLUMN,
    ValidationReport,
    assert_valid_report,
    validate_cleaned_dataframe,
    validate_raw_dataframe,
)


PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_placement_data.csv"


@dataclass(frozen=True)
class CleaningSummary:
    """Execution summary of the data cleaning pipeline."""

    raw_path: Path
    raw_sha256_before: str
    raw_sha256_after: str
    output_path: Path
    raw_shape: tuple[int, int]
    cleaned_shape: tuple[int, int]
    duplicates_removed: int
    raw_validation: ValidationReport
    cleaned_validation: ValidationReport
    reloaded_validation: ValidationReport


def _file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for file integrity verification."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names by stripping whitespace and converting to lowercase."""
    renamed = df.copy()
    renamed.columns = [str(col).strip().lower() for col in renamed.columns]
    return renamed


def clean_placement_dataframe(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Clean the raw placement DataFrame while preserving real values.

    - Standardizes column names and trims whitespace in string columns.
    - Removes the sequential identifier column `sl_no`.
    - Casts numerical columns and salary explicitly as float64.
    - Preserves `status` labels ('Placed', 'Not Placed').
    - Preserves NaN in `salary` for unplaced students (never imputed with 0).
    - Drops exact duplicate records if any exist.
    """
    df = standardize_column_names(raw_df)

    for col in CATEGORICAL_FEATURES + [TARGET_COLUMN]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    for col in NUMERICAL_FEATURES + [SALARY_COLUMN]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="raise").astype("float64")

    if ID_COLUMN in df.columns:
        df = df.drop(columns=[ID_COLUMN])

    before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before_dedup - len(df)

    # Enforce deterministic analytical column order
    df = df[CLEANED_COLUMNS]
    return df, duplicates_removed


def run_cleaning_pipeline(
    raw_csv_path: Path | None = None,
    output_csv_path: Path = PROCESSED_DATA_PATH,
) -> CleaningSummary:
    """Execute the complete cleaning, validation, and export pipeline."""
    csv_path = raw_csv_path if raw_csv_path is not None else locate_raw_csv()
    raw_sha256_before = _file_sha256(csv_path)

    raw_df = load_dataset(csv_path)
    raw_df_std = standardize_column_names(raw_df)
    raw_validation = validate_raw_dataframe(raw_df_std)
    assert_valid_report(raw_validation, stage="Raw dataset")

    cleaned_df, duplicates_removed = clean_placement_dataframe(raw_df_std)
    cleaned_validation = validate_cleaned_dataframe(
        cleaned_df, expected_rows=len(raw_df_std) - duplicates_removed
    )
    assert_valid_report(cleaned_validation, stage="Cleaned dataset")

    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(output_csv_path, index=False)

    reloaded_df = pd.read_csv(output_csv_path)
    reloaded_validation = validate_cleaned_dataframe(
        reloaded_df, expected_rows=len(cleaned_df)
    )
    assert_valid_report(reloaded_validation, stage="Reloaded cleaned CSV")

    raw_sha256_after = _file_sha256(csv_path)
    if raw_sha256_before != raw_sha256_after:
        raise RuntimeError("Raw dataset checksum changed unexpectedly!")

    return CleaningSummary(
        raw_path=csv_path,
        raw_sha256_before=raw_sha256_before,
        raw_sha256_after=raw_sha256_after,
        output_path=output_csv_path,
        raw_shape=raw_df.shape,
        cleaned_shape=cleaned_df.shape,
        duplicates_removed=duplicates_removed,
        raw_validation=raw_validation,
        cleaned_validation=cleaned_validation,
        reloaded_validation=reloaded_validation,
    )


def main() -> None:
    """CLI entry point for running data cleaning and verification."""
    summary = run_cleaning_pipeline()
    print("=" * 72)
    print("DATA CLEANING PIPELINE EXECUTION")
    print("=" * 72)
    print(f"Raw dataset: {summary.raw_path}")
    print(f"Raw shape: {summary.raw_shape}")
    print(f"Raw SHA-256 unchanged: {summary.raw_sha256_before == summary.raw_sha256_after}")
    print(f"Output saved: {summary.output_path}")
    print(f"Cleaned shape: {summary.cleaned_shape}")
    print(f"Duplicates removed: {summary.duplicates_removed}")
    print(f"Placed records: {summary.reloaded_validation.placed_count}")
    print(f"Not Placed records: {summary.reloaded_validation.not_placed_count}")
    print("Missing counts in saved cleaned CSV:")
    for col, cnt in summary.reloaded_validation.missing_counts.items():
        print(f"  {col}: {cnt}")
    print(
        "Salary integrity check -> "
        f"Placed nulls: {summary.reloaded_validation.placed_salary_nulls}, "
        f"Not Placed non-nulls: {summary.reloaded_validation.not_placed_salary_non_nulls}"
    )
    print("Validation passed:", summary.reloaded_validation.passed)


if __name__ == "__main__":
    main()
