"""
Schema, domain, and data-quality validation for Campus Placement Data Analytics.

Ensures raw and cleaned datasets adhere to verified dataset expectations,
including preserving NaN salaries for unplaced students.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


ID_COLUMN = "sl_no"
TARGET_COLUMN = "status"
SALARY_COLUMN = "salary"

NUMERICAL_FEATURES: list[str] = [
    "ssc_p",
    "hsc_p",
    "degree_p",
    "etest_p",
    "mba_p",
]

CATEGORICAL_FEATURES: list[str] = [
    "gender",
    "ssc_b",
    "hsc_b",
    "hsc_s",
    "degree_t",
    "workex",
    "specialisation",
]

CLEANED_COLUMNS: list[str] = (
    NUMERICAL_FEATURES + CATEGORICAL_FEATURES + [TARGET_COLUMN, SALARY_COLUMN]
)
RAW_COLUMNS: list[str] = [ID_COLUMN] + CLEANED_COLUMNS

EXPECTED_CATEGORIES: dict[str, set[str]] = {
    "gender": {"M", "F"},
    "ssc_b": {"Central", "Others"},
    "hsc_b": {"Central", "Others"},
    "hsc_s": {"Commerce", "Science", "Arts"},
    "degree_t": {"Comm&Mgmt", "Sci&Tech", "Others"},
    "workex": {"Yes", "No"},
    "specialisation": {"Mkt&Fin", "Mkt&HR"},
    "status": {"Placed", "Not Placed"},
}


@dataclass(frozen=True)
class ValidationReport:
    """Structured summary of dataset validation checks."""

    row_count: int
    column_count: int
    duplicate_count: int
    missing_counts: dict[str, int]
    placed_count: int
    not_placed_count: int
    placed_salary_nulls: int
    not_placed_salary_non_nulls: int
    passed: bool
    errors: list[str]


def _check_percentage_bounds(df: pd.DataFrame, columns: list[str]) -> list[str]:
    """Validate that percentage columns are numeric and within [0, 100]."""
    errors: list[str] = []
    for col in columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            errors.append(f"Column '{col}' must be numeric, found {df[col].dtype}.")
            continue
        out_of_range = df[(df[col] < 0.0) | (df[col] > 100.0)]
        if not out_of_range.empty:
            errors.append(
                f"Column '{col}' has {len(out_of_range)} value(s) outside [0, 100]."
            )
    return errors


def _check_categorical_values(df: pd.DataFrame, columns: list[str]) -> list[str]:
    """Validate that categorical columns contain only expected domain labels."""
    errors: list[str] = []
    for col in columns:
        expected = EXPECTED_CATEGORIES.get(col)
        if expected is None:
            continue
        observed = set(df[col].dropna().unique())
        unexpected = observed - expected
        if unexpected:
            errors.append(
                f"Column '{col}' contains unexpected value(s): {sorted(unexpected)}."
            )
    return errors


def _check_salary_integrity(df: pd.DataFrame) -> tuple[list[str], int, int, int, int]:
    """Verify salary is NaN strictly for Not Placed and positive for Placed."""
    errors: list[str] = []
    placed_mask = df[TARGET_COLUMN] == "Placed"
    not_placed_mask = df[TARGET_COLUMN] == "Not Placed"

    placed_count = int(placed_mask.sum())
    not_placed_count = int(not_placed_mask.sum())
    placed_salary_nulls = int(df.loc[placed_mask, SALARY_COLUMN].isna().sum())
    not_placed_salary_non_nulls = int(df.loc[not_placed_mask, SALARY_COLUMN].notna().sum())

    if placed_count == 0 or not_placed_count == 0:
        errors.append("Target column 'status' must contain both 'Placed' and 'Not Placed'.")
    if placed_salary_nulls > 0:
        errors.append(
            f"Found {placed_salary_nulls} missing salary value(s) among Placed students."
        )
    if not_placed_salary_non_nulls > 0:
        errors.append(
            f"Found {not_placed_salary_non_nulls} non-null salary value(s) among Not Placed students."
        )

    non_null_salaries = df[SALARY_COLUMN].dropna()
    if not pd.api.types.is_numeric_dtype(df[SALARY_COLUMN]):
        errors.append(f"Column '{SALARY_COLUMN}' must be numeric.")
    elif (non_null_salaries <= 0).any():
        errors.append("Non-null salary values must be strictly positive (> 0).")

    return (
        errors,
        placed_count,
        not_placed_count,
        placed_salary_nulls,
        not_placed_salary_non_nulls,
    )


def validate_raw_dataframe(df: pd.DataFrame) -> ValidationReport:
    """Validate the raw Kaggle Campus Recruitment DataFrame before cleaning."""
    errors: list[str] = []
    if df.empty:
        errors.append("Raw DataFrame is empty.")

    missing_cols = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing expected raw columns: {missing_cols}")
        return ValidationReport(
            row_count=len(df),
            column_count=df.shape[1],
            duplicate_count=int(df.duplicated().sum()),
            missing_counts={c: int(v) for c, v in df.isnull().sum().items()},
            placed_count=0,
            not_placed_count=0,
            placed_salary_nulls=0,
            not_placed_salary_non_nulls=0,
            passed=False,
            errors=errors,
        )

    if df[ID_COLUMN].isna().any() or df[ID_COLUMN].duplicated().any():
        errors.append(f"Identifier column '{ID_COLUMN}' contains nulls or duplicates.")

    non_salary_cols = [c for c in RAW_COLUMNS if c != SALARY_COLUMN]
    for col in non_salary_cols:
        null_cnt = int(df[col].isna().sum())
        if null_cnt > 0:
            errors.append(f"Unexpected {null_cnt} missing value(s) in '{col}'.")

    errors.extend(_check_percentage_bounds(df, NUMERICAL_FEATURES))
    errors.extend(_check_categorical_values(df, CATEGORICAL_FEATURES + [TARGET_COLUMN]))
    (
        salary_errors,
        placed_count,
        not_placed_count,
        placed_nulls,
        not_placed_non_nulls,
    ) = _check_salary_integrity(df)
    errors.extend(salary_errors)

    dup_count = int(df.duplicated().sum())
    return ValidationReport(
        row_count=len(df),
        column_count=df.shape[1],
        duplicate_count=dup_count,
        missing_counts={c: int(v) for c, v in df.isnull().sum().items()},
        placed_count=placed_count,
        not_placed_count=not_placed_count,
        placed_salary_nulls=placed_nulls,
        not_placed_salary_non_nulls=not_placed_non_nulls,
        passed=len(errors) == 0,
        errors=errors,
    )


def validate_cleaned_dataframe(
    df: pd.DataFrame,
    expected_rows: int = 215,
) -> ValidationReport:
    """Validate the cleaned analytical DataFrame prior to or after saving."""
    errors: list[str] = []
    if df.empty:
        errors.append("Cleaned DataFrame is empty.")

    if ID_COLUMN in df.columns:
        errors.append(f"Identifier column '{ID_COLUMN}' must be removed from cleaned dataset.")

    if list(df.columns) != CLEANED_COLUMNS:
        errors.append(
            f"Cleaned columns mismatch. Expected {CLEANED_COLUMNS}, got {list(df.columns)}."
        )

    if len(df) != expected_rows:
        errors.append(f"Expected {expected_rows} rows, found {len(df)}.")

    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        errors.append(f"Found {dup_count} duplicate record(s) in cleaned dataset.")

    non_salary_cols = [c for c in CLEANED_COLUMNS if c != SALARY_COLUMN]
    for col in non_salary_cols:
        if col in df.columns:
            null_cnt = int(df[col].isna().sum())
            if null_cnt > 0:
                errors.append(f"Unexpected {null_cnt} missing value(s) in '{col}'.")

    if set(CLEANED_COLUMNS).issubset(df.columns):
        errors.extend(_check_percentage_bounds(df, NUMERICAL_FEATURES))
        errors.extend(_check_categorical_values(df, CATEGORICAL_FEATURES + [TARGET_COLUMN]))
        (
            salary_errors,
            placed_count,
            not_placed_count,
            placed_nulls,
            not_placed_non_nulls,
        ) = _check_salary_integrity(df)
        errors.extend(salary_errors)
    else:
        placed_count = not_placed_count = placed_nulls = not_placed_non_nulls = 0

    return ValidationReport(
        row_count=len(df),
        column_count=df.shape[1],
        duplicate_count=dup_count,
        missing_counts={c: int(v) for c, v in df.isnull().sum().items()},
        placed_count=placed_count,
        not_placed_count=not_placed_count,
        placed_salary_nulls=placed_nulls,
        not_placed_salary_non_nulls=not_placed_non_nulls,
        passed=len(errors) == 0,
        errors=errors,
    )


def assert_valid_report(report: ValidationReport, stage: str) -> None:
    """Raise ValueError with full details if a ValidationReport failed."""
    if not report.passed:
        joined = "\n  - ".join(report.errors)
        raise ValueError(f"{stage} validation failed:\n  - {joined}")
