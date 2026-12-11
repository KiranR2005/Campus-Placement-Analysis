"""
Dataset inspection utilities for Project 1: Campus Placement Data Analytics.

Inspects the raw CSV dataset inside data/raw/ without modifying source data
or making assumptions about column names prior to loading.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def locate_raw_csv(raw_dir: Path = RAW_DATA_DIR) -> Path:
    """Locate the raw CSV file inside the given raw data directory."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_dir}")

    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in: {raw_dir}")
    if len(csv_files) > 1:
        names = ", ".join(p.name for p in csv_files)
        raise ValueError(
            f"Multiple CSV files found in {raw_dir} ({names}). "
            "Specify the target CSV path explicitly."
        )
    return csv_files[0]


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load a CSV dataset into a Pandas DataFrame without mutating the source file."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")
    return pd.read_csv(csv_path)


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Compute structural, missing-value, duplicate, and statistical summaries."""
    numerical_cols = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    missing_counts = df.isnull().sum()
    missing_pct = (missing_counts / len(df) * 100).round(2) if len(df) > 0 else 0.0
    missing_summary = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing_count": missing_counts,
            "missing_pct": missing_pct,
        }
    )

    categorical_uniques: dict[str, dict[Any, int]] = {
        col: df[col].value_counts(dropna=False).to_dict()
        for col in categorical_cols
    }

    return {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "numerical_columns": numerical_cols,
        "categorical_columns": categorical_cols,
        "head_10": df.head(10),
        "missing_summary": missing_summary,
        "duplicate_rows": int(df.duplicated().sum()),
        "numerical_describe": df[numerical_cols].describe().T if numerical_cols else pd.DataFrame(),
        "categorical_describe": df[categorical_cols].describe().T if categorical_cols else pd.DataFrame(),
        "categorical_uniques": categorical_uniques,
    }


def print_inspection_report(csv_path: Path, summary: dict[str, Any]) -> None:
    """Print a structured dataset inspection report to stdout."""
    rows, cols = summary["shape"]
    print("=" * 72)
    print("CAMPUS PLACEMENT DATASET INSPECTION")
    print("=" * 72)
    print(f"File: {csv_path}")
    print(f"Dimensions: {rows} rows x {cols} columns")
    print(f"Duplicate rows (exact match): {summary['duplicate_rows']}")

    print("\n--- Column Names ---")
    print(summary["columns"])

    print(f"\nNumerical columns ({len(summary['numerical_columns'])}): {summary['numerical_columns']}")
    print(f"Categorical columns ({len(summary['categorical_columns'])}): {summary['categorical_columns']}")

    print("\n--- First 10 Records ---")
    with pd.option_context("display.max_columns", None, "display.width", 1000):
        print(summary["head_10"].to_string())

    print("\n--- Data Types & Missing Value Summary ---")
    print(summary["missing_summary"].to_string())

    print("\n--- Numerical Descriptive Statistics ---")
    if not summary["numerical_describe"].empty:
        with pd.option_context("display.max_columns", None, "display.width", 1000):
            print(summary["numerical_describe"].round(4).to_string())

    print("\n--- Categorical Descriptive Statistics ---")
    if not summary["categorical_describe"].empty:
        with pd.option_context("display.max_columns", None, "display.width", 1000):
            print(summary["categorical_describe"].to_string())

    print("\n--- Unique Values in Categorical Columns ---")
    for col, counts in summary["categorical_uniques"].items():
        print(f"  {col}: {counts}")


def main() -> None:
    """Run Phase 1 dataset inspection on the raw CSV in data/raw/."""
    csv_path = locate_raw_csv()
    df = load_dataset(csv_path)
    summary = inspect_dataset(df)
    print_inspection_report(csv_path, summary)


if __name__ == "__main__":
    main()
