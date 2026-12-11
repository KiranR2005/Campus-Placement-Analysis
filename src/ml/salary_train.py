"""
Salary Regression Training Module (Phase 7).

Trains regression models strictly on Placed records with valid positive salary_lpa
using pre-offer student attributes only (excludes student_id, placement_status,
company_name, company_type, and salary_lpa from predictors). Never reuses placement
classification models for salary estimation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from database.repositories.student_repository import get_active_students_df
from database.sqlite_connection import DEFAULT_SQLITE_DB_PATH
from src.data_management.dataset_generator import SYNTHETIC_CSV_PATH
from src.ml.extended_classification import (
    EXTENDED_CATEGORICAL_FEATURES,
    EXTENDED_NUMERIC_FEATURES,
    engineer_extended_features,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"

SALARY_MODEL_NAMES: dict[str, str] = {
    "linear_regression": "Linear Regression",
    "decision_tree_regressor": "Decision Tree Regressor",
    "random_forest_regressor": "Random Forest Regressor",
}

FORBIDDEN_SALARY_PREDICTORS: list[str] = [
    "student_id",
    "placement_status",
    "salary_lpa",
    "company_name",
    "company_type",
]


@dataclass(frozen=True)
class SalaryTrainingArtifacts:
    """Artifacts returned from training salary regression pipelines."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    pipelines: dict[str, Pipeline]
    model_paths: dict[str, Path]


def build_salary_preprocessor() -> ColumnTransformer:
    """Build unfitted StandardScaler + OneHotEncoder preprocessor for salary predictors."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), EXTENDED_NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                EXTENDED_CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def get_salary_regressors(random_state: int = 42) -> dict[str, Any]:
    """
    Return the 3 regression estimators wrapped with log1p/expm1 target transform
    to handle right-skewed salary distributions cleanly.
    """
    return {
        "linear_regression": TransformedTargetRegressor(
            regressor=LinearRegression(),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
        "decision_tree_regressor": TransformedTargetRegressor(
            regressor=DecisionTreeRegressor(
                max_depth=7, min_samples_leaf=20, random_state=random_state
            ),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
        "random_forest_regressor": TransformedTargetRegressor(
            regressor=RandomForestRegressor(
                n_estimators=150,
                max_depth=12,
                min_samples_leaf=8,
                random_state=random_state,
                n_jobs=-1,
            ),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
    }


def build_salary_pipeline(estimator: Any) -> Pipeline:
    """Combine salary preprocessor and regressor in one leak-free Pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_salary_preprocessor()),
            ("regressor", estimator),
        ]
    )


def prepare_placed_salary_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Filter strictly to Placed students with positive non-null salary_lpa."""
    placed = df[
        (df["placement_status"] == "Placed") & (df["salary_lpa"].notna()) & (df["salary_lpa"] > 0)
    ].copy()
    if placed.empty:
        raise ValueError("No valid Placed records with positive salary_lpa found.")
    X = engineer_extended_features(placed)
    y = placed["salary_lpa"].astype(float)
    return X, y


def train_and_save_salary_models(
    df: pd.DataFrame | None = None,
    models_dir: Path = MODELS_DIR,
    db_path: Path = DEFAULT_SQLITE_DB_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> SalaryTrainingArtifacts:
    """Train all 3 salary regressors strictly on Placed training rows and save pipelines."""
    if df is None:
        df = get_active_students_df(db_path=db_path)
        if df.empty:
            df = pd.read_csv(SYNTHETIC_CSV_PATH)

    X, y = prepare_placed_salary_data(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    regressors = get_salary_regressors(random_state=random_state)
    pipelines: dict[str, Pipeline] = {}
    model_paths: dict[str, Path] = {}

    for key, est in regressors.items():
        pipe = build_salary_pipeline(est)
        pipe.fit(X_train, y_train)
        pipelines[key] = pipe

        out_path = models_dir / f"salary_{key}_pipeline.joblib"
        joblib.dump(pipe, out_path)
        model_paths[key] = out_path

    return SalaryTrainingArtifacts(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        pipelines=pipelines,
        model_paths=model_paths,
    )
