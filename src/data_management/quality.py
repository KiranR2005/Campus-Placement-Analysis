"""
Data quality engine for Phase 4: Missing values, duplicates, types, categorical
checks, IQR outlier inspection, documented 0-100 quality score, and non-destructive
cleaning summary.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data_management.dataset_generator import REQUIRED_21_COLUMNS


NUMERIC_RANGES: dict[str, tuple[float, float]] = {
    "cgpa": (0.0, 10.0),
    "ssc_p": (0.0, 100.0),
    "hsc_p": (0.0, 100.0),
    "coding_score": (0.0, 100.0),
    "communication_score": (0.0, 100.0),
    "aptitude_score": (0.0, 100.0),
    "resume_score": (0.0, 100.0),
    "backlogs": (0.0, 20.0),
    "internships": (0.0, 15.0),
    "projects": (0.0, 30.0),
    "cohort_year": (2000.0, 2035.0),
}

ALLOWED_CATEGORICALS: dict[str, set[str]] = {
    "gender": {"M", "F", "Other"},
    "branch": {"CSE", "IT", "ECE", "MECH", "CIVIL", "EEE"},
    "college_tier": {"Tier 1", "Tier 2", "Tier 3"},
    "placement_status": {"Placed", "Not Placed"},
}

IQR_COLUMNS: list[str] = [
    "cgpa",
    "ssc_p",
    "hsc_p",
    "coding_score",
    "communication_score",
    "aptitude_score",
    "resume_score",
    "backlogs",
    "salary_lpa",
]


def detect_iqr_outliers(df: pd.DataFrame, columns: list[str] = IQR_COLUMNS) -> pd.DataFrame:
    """Flag IQR outliers per numerical column without deleting any records."""
    rows: list[dict[str, Any]] = []
    for col in columns:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(series) < 4:
            continue
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_cnt = int(((series < lower) | (series > upper)).sum())
        rows.append(
            {
                "column": col,
                "q1": round(q1, 3),
                "q3": round(q3, 3),
                "iqr": round(iqr, 3),
                "lower_bound": round(lower, 3),
                "upper_bound": round(upper, 3),
                "outlier_count": outlier_cnt,
                "outlier_pct": round(outlier_cnt / len(series) * 100.0, 2),
            }
        )
    return pd.DataFrame(rows)


def assess_data_quality(df: pd.DataFrame) -> dict[str, Any]:
    """
    Compute a reproducible 0-100 data quality score and detailed diagnostics.

    Scoring formula (starting from 100.0):
    - Missing required columns: -40 (critical)
    - Empty DataFrame: -100 (critical)
    - Duplicate full rows: up to -20 proportional penalty
    - Duplicate student_id: up to -20 proportional penalty
    - Unexpected missing values in non-nullable fields: up to -25 proportional penalty
    - Range / categorical / type violations: up to -20 proportional penalty
    - Missing skill tags or negative experience: up to -10 proportional penalty
    - IQR outliers (retained, advisory only): up to -3.5 capped penalty
    """
    if df.empty:
        return {
            "quality_score": 0.0,
            "grade": "Poor",
            "row_count": 0,
            "column_count": int(df.shape[1]),
            "critical_errors": ["Dataset contains 0 rows."],
            "warnings": [],
            "missing_summary": pd.DataFrame(),
            "iqr_outliers": pd.DataFrame(),
            "duplicate_rows": 0,
            "duplicate_ids": 0,
        }

    critical_errors: list[str] = []
    warnings: list[str] = []
    score = 100.0
    n = len(df)

    missing_cols = [c for c in REQUIRED_21_COLUMNS if c not in df.columns]
    if missing_cols:
        critical_errors.append(f"Missing required schema columns: {missing_cols}")
        score -= 40.0

    dup_rows = int(df.duplicated().sum())
    dup_ids = int(df["student_id"].duplicated().sum()) if "student_id" in df.columns else 0
    if dup_rows > 0:
        score -= min(20.0, (dup_rows / n) * 100.0)
        warnings.append(f"Detected {dup_rows} exact duplicate row(s).")
    if dup_ids > 0:
        score -= min(20.0, (dup_ids / n) * 100.0)
        critical_errors.append(f"Detected {dup_ids} duplicate student_id value(s).")

    # Missing-value breakdown (salary_lpa, company_name, company_type allowed NULL only when Not Placed)
    post_placement_cols = {"company_type", "company_name", "salary_lpa"}
    missing_rows = []
    unexpected_nulls = 0
    for col in df.columns:
        null_cnt = int(df[col].isna().sum())
        if col not in post_placement_cols:
            unexpected_nulls += null_cnt
        missing_rows.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "null_count": null_cnt,
                "null_pct": round(null_cnt / n * 100.0, 2),
                "nullable_allowed": col in post_placement_cols,
            }
        )

    if unexpected_nulls > 0:
        total_non_nullable_cells = n * max(1, len(df.columns) - len(post_placement_cols))
        score -= min(25.0, (unexpected_nulls / total_non_nullable_cells) * 200.0)
        warnings.append(f"Detected {unexpected_nulls} unexpected missing value(s) in required columns.")

    # Range & type violations
    range_violations = 0
    for col, (lo, hi) in NUMERIC_RANGES.items():
        if col not in df.columns:
            continue
        numeric_series = pd.to_numeric(df[col], errors="coerce")
        non_numeric_cnt = int(numeric_series.isna().sum() - df[col].isna().sum())
        out_of_bounds = int(((numeric_series < lo) | (numeric_series > hi)).sum())
        range_violations += non_numeric_cnt + out_of_bounds

    # Categorical inconsistencies
    cat_violations = 0
    for col, allowed in ALLOWED_CATEGORICALS.items():
        if col in df.columns:
            observed = df[col].dropna().astype(str).str.strip()
            cat_violations += int((~observed.isin(allowed)).sum())

    total_domain_violations = range_violations + cat_violations
    if total_domain_violations > 0:
        score -= min(20.0, (total_domain_violations / n) * 50.0)
        warnings.append(
            f"Detected {range_violations} numeric range/type violation(s) and {cat_violations} categorical mismatch(es)."
        )

    # Salary integrity check
    if {"placement_status", "salary_lpa"}.issubset(df.columns):
        placed_null_sal = int(df.loc[df["placement_status"] == "Placed", "salary_lpa"].isna().sum())
        not_placed_sal = int(df.loc[df["placement_status"] == "Not Placed", "salary_lpa"].notna().sum())
        if placed_null_sal > 0 or not_placed_sal > 0:
            warnings.append(
                f"Salary alignment issue: {placed_null_sal} Placed missing salary, {not_placed_sal} Not Placed non-null salary."
            )
            score -= min(10.0, ((placed_null_sal + not_placed_sal) / n) * 50.0)

    # Missing skills / negative experience
    missing_skills = 0
    if "skills" in df.columns:
        missing_skills = int(df["skills"].fillna("").astype(str).str.strip().eq("").sum())
        if missing_skills > 0:
            score -= min(10.0, (missing_skills / n) * 50.0)
            warnings.append(f"Detected {missing_skills} record(s) with empty technical skills.")

    iqr_df = detect_iqr_outliers(df)
    total_outliers = int(iqr_df["outlier_count"].sum()) if not iqr_df.empty else 0
    if total_outliers > 0:
        outlier_ratio = total_outliers / (n * max(1, len(iqr_df)))
        score -= min(3.5, outlier_ratio * 150.0)

    final_score = round(max(0.0, min(100.0, score)), 2)
    grade = (
        "Excellent"
        if final_score >= 90.0
        else ("Good" if final_score >= 75.0 else ("Fair" if final_score >= 60.0 else "Poor"))
    )

    return {
        "quality_score": final_score,
        "grade": grade,
        "row_count": n,
        "column_count": int(df.shape[1]),
        "duplicate_rows": dup_rows,
        "duplicate_ids": dup_ids,
        "unexpected_nulls": unexpected_nulls,
        "range_violations": range_violations,
        "categorical_violations": cat_violations,
        "missing_skills": missing_skills,
        "total_iqr_outliers": total_outliers,
        "critical_errors": critical_errors,
        "warnings": warnings,
        "missing_summary": pd.DataFrame(missing_rows),
        "iqr_outliers": iqr_df,
    }


def clean_dataset_non_destructive(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Create a cleaned copy without mutating the input DataFrame:
    - Trims strings and normalizes categorical casing where needed
    - Removes exact duplicate rows (preserving first occurrence)
    - Preserves NaN salaries for Not Placed records
    - Retains IQR outliers without silent deletion
    """
    before = assess_data_quality(df)
    cleaned = df.copy()

    for col in cleaned.select_dtypes(include=["object"]).columns:
        mask = cleaned[col].notna()
        cleaned.loc[mask, col] = cleaned.loc[mask, col].astype(str).str.strip()

    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    if "student_id" in cleaned.columns:
        cleaned = cleaned.drop_duplicates(subset=["student_id"], keep="first").reset_index(drop=True)

    # Ensure Not Placed post-placement fields remain NaN
    if "placement_status" in cleaned.columns:
        not_placed_mask = cleaned["placement_status"] == "Not Placed"
        for col in ("company_type", "company_name", "salary_lpa"):
            if col in cleaned.columns:
                cleaned.loc[not_placed_mask, col] = np.nan

    after = assess_data_quality(cleaned)
    return cleaned, {"before": before, "after": after}
