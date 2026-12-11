"""
Model training module for Project 1: Campus Placement Data Analytics.

Trains Logistic Regression, Decision Tree, and Random Forest classifiers inside
leak-free Scikit-learn Pipelines (StandardScaler + OneHotEncoder fitted strictly
on training data) and persists trained pipelines to models/.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing.ml_preprocessor import (
    FEATURE_COLUMNS,
    build_preprocessor,
    encode_target_labels,
    prepare_features_and_target,
)
from src.preprocessing.validation import assert_valid_report, validate_cleaned_dataframe


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEANED_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_placement_data.csv"
MODELS_DIR = PROJECT_ROOT / "models"

RANDOM_STATE = 42
TEST_SIZE = 0.2

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
}


@dataclass(frozen=True)
class TrainingArtifacts:
    """Container holding split datasets, trained pipelines, and saved file paths."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    y_train_labels: pd.Series
    y_test_labels: pd.Series
    pipelines: dict[str, Pipeline]
    model_paths: dict[str, Path]
    model_configs: dict[str, dict[str, Any]]


def get_model_definitions(random_state: int = RANDOM_STATE) -> dict[str, dict[str, Any]]:
    """
    Return reproducible model definitions and documented hyperparameters.

    Uses class_weight='balanced' across all three classifiers to account for the
    moderate 68.84% Placed / 31.16% Not Placed class imbalance, and applies
    depth/leaf constraints on tree models to limit overfitting on n=172 train rows.
    """
    return {
        "logistic_regression": {
            "display_name": MODEL_DISPLAY_NAMES["logistic_regression"],
            "estimator": LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=random_state,
            ),
            "params": {
                "max_iter": 1000,
                "class_weight": "balanced",
                "random_state": random_state,
            },
        },
        "decision_tree": {
            "display_name": MODEL_DISPLAY_NAMES["decision_tree"],
            "estimator": DecisionTreeClassifier(
                max_depth=4,
                min_samples_leaf=5,
                class_weight="balanced",
                random_state=random_state,
            ),
            "params": {
                "max_depth": 4,
                "min_samples_leaf": 5,
                "class_weight": "balanced",
                "random_state": random_state,
            },
        },
        "random_forest": {
            "display_name": MODEL_DISPLAY_NAMES["random_forest"],
            "estimator": RandomForestClassifier(
                n_estimators=200,
                max_depth=6,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=random_state,
            ),
            "params": {
                "n_estimators": 200,
                "max_depth": 6,
                "min_samples_leaf": 3,
                "class_weight": "balanced",
                "random_state": random_state,
            },
        },
    }


def load_ml_dataset(csv_path: Path = CLEANED_CSV_PATH) -> pd.DataFrame:
    """Load and validate the cleaned placement dataset read-only."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {csv_path}")
    df = pd.read_csv(csv_path)
    report = validate_cleaned_dataframe(df, expected_rows=len(df))
    assert_valid_report(report, stage="ML cleaned dataset")
    return df


def split_dataset_for_ml(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Separate the 12 non-leakage features and target, then perform stratified 80/20 split.
    """
    X, y_labels = prepare_features_and_target(df, feature_columns=FEATURE_COLUMNS)
    y_encoded = encode_target_labels(y_labels)

    X_train, X_test, y_train, y_test, y_train_labels, y_test_labels = train_test_split(
        X,
        y_encoded,
        y_labels,
        test_size=test_size,
        random_state=random_state,
        stratify=y_encoded,
    )
    return X_train, X_test, y_train, y_test, y_train_labels, y_test_labels


def build_model_pipeline(estimator: Any) -> Pipeline:
    """Wrap an unfitted preprocessor and classifier in a Scikit-learn Pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator),
        ]
    )


def train_and_save_models(
    csv_path: Path = CLEANED_CSV_PATH,
    models_dir: Path = MODELS_DIR,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> TrainingArtifacts:
    """
    Train all three placement classifiers strictly on the 80% training split
    and save their complete fitted preprocessing + classification pipelines.
    """
    df = load_ml_dataset(csv_path)
    X_train, X_test, y_train, y_test, y_train_labels, y_test_labels = split_dataset_for_ml(
        df,
        test_size=test_size,
        random_state=random_state,
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    definitions = get_model_definitions(random_state=random_state)
    pipelines: dict[str, Pipeline] = {}
    model_paths: dict[str, Path] = {}
    model_configs: dict[str, dict[str, Any]] = {}

    for key, spec in definitions.items():
        pipeline = build_model_pipeline(spec["estimator"])
        # Fit preprocessor + estimator strictly on training split only
        pipeline.fit(X_train, y_train)
        pipelines[key] = pipeline

        out_path = models_dir / f"{key}_pipeline.joblib"
        joblib.dump(pipeline, out_path)
        model_paths[key] = out_path
        model_configs[key] = {
            "display_name": spec["display_name"],
            "params": spec["params"],
        }

    return TrainingArtifacts(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        y_train_labels=y_train_labels,
        y_test_labels=y_test_labels,
        pipelines=pipelines,
        model_paths=model_paths,
        model_configs=model_configs,
    )


def main() -> None:
    """CLI entry point for training and persisting all placement models."""
    artifacts = train_and_save_models()
    print("=" * 72)
    print("ML MODEL TRAINING COMPLETE (TRAIN SPLIT ONLY)")
    print("=" * 72)
    print(
        f"Training samples: {len(artifacts.X_train)} "
        f"({artifacts.y_train_labels.value_counts().to_dict()})"
    )
    print(
        f"Hold-out test samples: {len(artifacts.X_test)} "
        f"({artifacts.y_test_labels.value_counts().to_dict()})"
    )
    print(f"Predictors used ({artifacts.X_train.shape[1]}): {artifacts.X_train.columns.tolist()}")
    print("\nSaved complete pipelines:")
    for key, path in artifacts.model_paths.items():
        print(f"  - {key}: {path}")


if __name__ == "__main__":
    main()
