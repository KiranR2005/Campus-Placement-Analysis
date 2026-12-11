"""
Leak-free Scikit-learn preprocessing pipeline for Campus Placement ML prediction.

Prepares numerical and categorical predictors while explicitly excluding `sl_no`
and `salary` (target leakage) from classification features, and fits
transformations strictly on the training split.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing.validation import (
    CATEGORICAL_FEATURES,
    ID_COLUMN,
    NUMERICAL_FEATURES,
    SALARY_COLUMN,
    TARGET_COLUMN,
)


FEATURE_COLUMNS: list[str] = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
EXCLUDED_FEATURES: list[str] = [ID_COLUMN, SALARY_COLUMN]
TARGET_MAPPING: dict[str, int] = {"Not Placed": 0, "Placed": 1}
INVERSE_TARGET_MAPPING: dict[int, str] = {v: k for k, v in TARGET_MAPPING.items()}


@dataclass(frozen=True)
class PreparedSplitData:
    """Container holding train/test splits before and after fitting the preprocessor."""

    X_train_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    X_train_transformed: np.ndarray
    X_test_transformed: np.ndarray
    y_train: pd.Series
    y_test: pd.Series
    y_train_labels: pd.Series
    y_test_labels: pd.Series
    preprocessor: ColumnTransformer
    feature_names: list[str]


def encode_target_labels(y: pd.Series) -> pd.Series:
    """Encode original target labels ('Placed'/'Not Placed') to binary (1/0)."""
    unknown = set(y.dropna().unique()) - set(TARGET_MAPPING)
    if unknown:
        raise ValueError(f"Unexpected target labels encountered: {sorted(unknown)}")
    return y.map(TARGET_MAPPING).astype("int64")


def decode_target_labels(y_encoded: pd.Series | np.ndarray) -> pd.Series:
    """Convert binary target values (1/0) back to original placement status labels."""
    series = pd.Series(y_encoded)
    return series.map(INVERSE_TARGET_MAPPING)


def prepare_features_and_target(
    df: pd.DataFrame,
    feature_columns: list[str] = FEATURE_COLUMNS,
    target_column: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate validated predictors X and original target labels y.

    Explicitly guards against data leakage by forbidding `sl_no` or `salary`
    from appearing in `feature_columns`.
    """
    leaked = [col for col in EXCLUDED_FEATURES if col in feature_columns]
    if leaked:
        raise ValueError(
            f"Forbidden column(s) in ML features (identifier/leakage risk): {leaked}"
        )

    required = set(feature_columns) | {target_column}
    missing = sorted(required - set(df.columns))
    if missing:
        raise KeyError(f"Required column(s) missing from DataFrame: {missing}")

    X = df[list(feature_columns)].copy()
    y_labels = df[target_column].copy()
    return X, y_labels


def build_preprocessor(
    numerical_features: list[str] = NUMERICAL_FEATURES,
    categorical_features: list[str] = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """
    Build an unfitted Scikit-learn ColumnTransformer.

    - Numerical features: StandardScaler
    - Categorical features: OneHotEncoder(handle_unknown='ignore')
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, list(numerical_features)),
            ("cat", categorical_pipeline, list(categorical_features)),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def split_and_fit_preprocessor(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> PreparedSplitData:
    """
    Perform a stratified train/test split and fit the preprocessor ONLY on X_train.

    Preserves original string target labels alongside encoded binary targets
    for downstream reporting and interpretability.
    """
    X, y_labels = prepare_features_and_target(df)
    y_encoded = encode_target_labels(y_labels)

    X_train_raw, X_test_raw, y_train, y_test, y_train_labels, y_test_labels = (
        train_test_split(
            X,
            y_encoded,
            y_labels,
            test_size=test_size,
            random_state=random_state,
            stratify=y_encoded,
        )
    )

    preprocessor = build_preprocessor()
    X_train_transformed = preprocessor.fit_transform(X_train_raw)
    X_test_transformed = preprocessor.transform(X_test_raw)
    feature_names = preprocessor.get_feature_names_out().tolist()

    return PreparedSplitData(
        X_train_raw=X_train_raw,
        X_test_raw=X_test_raw,
        X_train_transformed=X_train_transformed,
        X_test_transformed=X_test_transformed,
        y_train=y_train,
        y_test=y_test,
        y_train_labels=y_train_labels,
        y_test_labels=y_test_labels,
        preprocessor=preprocessor,
        feature_names=feature_names,
    )
