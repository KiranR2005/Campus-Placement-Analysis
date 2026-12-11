"""
Reusable placement prediction module for Project 1: Campus Placement Data Analytics.

Loads a persisted Scikit-learn Pipeline (fitted preprocessor + classifier),
validates new student feature inputs (explicitly rejecting `salary` or `sl_no`),
and returns predicted placement status and class probabilities.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.ml.train_models import MODEL_DISPLAY_NAMES, MODELS_DIR
from src.preprocessing.ml_preprocessor import (
    EXCLUDED_FEATURES,
    FEATURE_COLUMNS,
    INVERSE_TARGET_MAPPING,
)
from src.preprocessing.validation import (
    CATEGORICAL_FEATURES,
    EXPECTED_CATEGORIES,
    NUMERICAL_FEATURES,
)


METADATA_PATH = MODELS_DIR / "model_metadata.json"


class PredictionInputError(ValueError):
    """Raised when student prediction input is missing, malformed, or leaks forbidden fields."""


def validate_student_input(
    student_data: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame,
    strict_categories: bool = True,
) -> pd.DataFrame:
    """
    Validate and normalize new student input record(s) into a DataFrame matching
    the 12 allowed ML predictors.

    Explicitly forbids `salary` and `sl_no` from being passed as prediction inputs.
    """
    if isinstance(student_data, dict):
        df = pd.DataFrame([student_data])
    elif isinstance(student_data, list):
        if not student_data or not all(isinstance(item, dict) for item in student_data):
            raise PredictionInputError(
                "student_data list must contain one or more non-empty dictionaries."
            )
        df = pd.DataFrame(student_data)
    elif isinstance(student_data, pd.DataFrame):
        df = student_data.copy()
    else:
        raise PredictionInputError(
            "student_data must be a dict, list of dicts, or pandas DataFrame."
        )

    if df.empty:
        raise PredictionInputError("student_data contains zero records.")

    forbidden_present = [col for col in EXCLUDED_FEATURES if col in df.columns]
    if forbidden_present:
        raise PredictionInputError(
            f"Forbidden column(s) provided in prediction input: {forbidden_present}. "
            "Salary and sequential IDs must never be used for placement prediction."
        )

    missing_cols = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_cols:
        raise PredictionInputError(
            f"Missing required student feature(s): {missing_cols}"
        )

    df = df[FEATURE_COLUMNS].copy()

    # Validate numerical percentage columns
    for col in NUMERICAL_FEATURES:
        if df[col].isna().any():
            raise PredictionInputError(f"Numerical feature '{col}' cannot be null/NaN.")
        try:
            df[col] = pd.to_numeric(df[col], errors="raise").astype("float64")
        except (TypeError, ValueError) as exc:
            raise PredictionInputError(
                f"Numerical feature '{col}' must contain numeric values."
            ) from exc

        invalid_range = df[(df[col] < 0.0) | (df[col] > 100.0)]
        if not invalid_range.empty:
            raise PredictionInputError(
                f"Numerical feature '{col}' must be between 0 and 100."
            )

    # Validate categorical features
    for col in CATEGORICAL_FEATURES:
        if df[col].isna().any():
            raise PredictionInputError(f"Categorical feature '{col}' cannot be null/NaN.")
        df[col] = df[col].astype(str).str.strip()
        if (df[col] == "").any():
            raise PredictionInputError(f"Categorical feature '{col}' cannot be empty.")
        if strict_categories and col in EXPECTED_CATEGORIES:
            allowed = EXPECTED_CATEGORIES[col]
            observed = set(df[col].unique())
            unexpected = observed - allowed
            if unexpected:
                raise PredictionInputError(
                    f"Unexpected value(s) for '{col}': {sorted(unexpected)}. "
                    f"Allowed values: {sorted(allowed)}"
                )

    return df


def resolve_default_model_key(models_dir: Path = MODELS_DIR) -> str:
    """Resolve the best model key from model_metadata.json or fallback to random_forest."""
    metadata_file = models_dir / "model_metadata.json"
    if metadata_file.exists():
        payload = json.loads(metadata_file.read_text(encoding="utf-8"))
        best_key = payload.get("best_model_key")
        if isinstance(best_key, str) and (models_dir / f"{best_key}_pipeline.joblib").exists():
            return best_key

    for fallback in ("logistic_regression", "random_forest", "decision_tree"):
        if (models_dir / f"{fallback}_pipeline.joblib").exists():
            return fallback

    raise FileNotFoundError(
        f"No trained model pipelines found in {models_dir}. Run train_models first."
    )


def load_trained_pipeline(
    model_name: str | None = None,
    models_dir: Path = MODELS_DIR,
) -> tuple[Pipeline, str]:
    """Load a persisted preprocessing + classification Pipeline from models/."""
    key = model_name if model_name is not None else resolve_default_model_key(models_dir)
    if key not in MODEL_DISPLAY_NAMES:
        raise PredictionInputError(
            f"Unknown model {key!r}. Choose from: {sorted(MODEL_DISPLAY_NAMES.keys())}"
        )

    model_path = models_dir / f"{key}_pipeline.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model file not found: {model_path}")

    pipeline = joblib.load(model_path)
    return pipeline, key


def predict_placement(
    student_data: dict[str, Any] | list[dict[str, Any]] | pd.DataFrame,
    model_name: str | None = None,
    models_dir: Path = MODELS_DIR,
    strict_categories: bool = True,
) -> list[dict[str, Any]]:
    """
    Validate student input(s), apply the saved ML pipeline, and return predicted
    placement status and class probabilities for each record.
    """
    features_df = validate_student_input(
        student_data,
        strict_categories=strict_categories,
    )
    pipeline, used_key = load_trained_pipeline(model_name=model_name, models_dir=models_dir)

    pred_codes = pipeline.predict(features_df)
    probs = pipeline.predict_proba(features_df) if hasattr(pipeline, "predict_proba") else None

    results: list[dict[str, Any]] = []
    for idx, code in enumerate(pred_codes):
        code_int = int(code)
        prob_not_placed: float | None = None
        prob_placed: float | None = None
        if probs is not None:
            prob_not_placed = round(float(probs[idx, 0]), 4)
            prob_placed = round(float(probs[idx, 1]), 4)

        results.append(
            {
                "predicted_status": INVERSE_TARGET_MAPPING[code_int],
                "predicted_code": code_int,
                "probability_placed": prob_placed,
                "probability_not_placed": prob_not_placed,
                "model_key": used_key,
                "model_name": MODEL_DISPLAY_NAMES[used_key],
            }
        )

    return results
