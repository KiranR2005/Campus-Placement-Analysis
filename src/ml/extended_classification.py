"""
Extended Placement Classification Pipeline for the 9,000-row x 21-attribute dataset (Phase 6).

Preserves the original 215-row Kaggle ML modules (train_models.py, evaluate_models.py,
predict.py) completely untouched while providing full-suite placement classification on
the 21-attribute dataset with strict leakage prevention (excludes student_id,
placement_status, company_type, company_name, and salary_lpa).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from database.repositories.student_repository import get_active_students_df, get_active_version_id, log_audit_event
from database.sqlite_connection import DEFAULT_SQLITE_DB_PATH, sqlite_transaction
from src.data_management.dataset_generator import SYNTHETIC_CSV_PATH


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
EXTENDED_CLF_METADATA_PATH = MODELS_DIR / "extended_clf_metadata.json"

EXTENDED_NUMERIC_FEATURES: list[str] = [
    "cgpa",
    "ssc_p",
    "hsc_p",
    "coding_score",
    "communication_score",
    "aptitude_score",
    "resume_score",
    "backlogs",
    "internships",
    "projects",
    "skill_count",
]

EXTENDED_CATEGORICAL_FEATURES: list[str] = [
    "gender",
    "branch",
    "college_tier",
    "target_role",
]

EXTENDED_INPUT_FIELDS: list[str] = [
    "cgpa",
    "ssc_p",
    "hsc_p",
    "coding_score",
    "communication_score",
    "aptitude_score",
    "resume_score",
    "backlogs",
    "internships",
    "projects",
    "skills",
    "gender",
    "branch",
    "college_tier",
    "target_role",
]

FORBIDDEN_EXTENDED_FIELDS: list[str] = [
    "student_id",
    "placement_status",
    "company_type",
    "company_name",
    "salary_lpa",
]

EXTENDED_CLF_NAMES: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
}


def engineer_extended_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive pre-placement feature frame including `skill_count`, excluding leakage fields."""
    work = df.copy()
    if "skill_count" not in work.columns:
        work["skill_count"] = (
            work["skills"]
            .fillna("")
            .astype(str)
            .apply(lambda s: len([tok for tok in s.split(",") if tok.strip()]))
        )
    cols = EXTENDED_NUMERIC_FEATURES + EXTENDED_CATEGORICAL_FEATURES
    return work[cols].copy()


def _build_extended_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), EXTENDED_NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), EXTENDED_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def _get_classifiers(random_state: int = 42) -> dict[str, Any]:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=random_state
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=7, min_samples_leaf=20, class_weight="balanced", random_state=random_state
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=8,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def train_and_evaluate_extended_classifiers(
    df: pd.DataFrame | None = None,
    models_dir: Path = MODELS_DIR,
    metadata_path: Path = EXTENDED_CLF_METADATA_PATH,
    db_path: Path = DEFAULT_SQLITE_DB_PATH,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train, cross-validate, evaluate, and save extended placement classifiers."""
    if df is None:
        df = get_active_students_df(db_path=db_path)
        if df.empty:
            df = pd.read_csv(SYNTHETIC_CSV_PATH)

    X = engineer_extended_features(df)
    y = (df["placement_status"] == "Placed").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    estimators = _get_classifiers(random_state=random_state)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    metrics_rows: list[dict[str, Any]] = []
    confusion_matrices: dict[str, list[list[int]]] = {}
    pipelines: dict[str, Pipeline] = {}
    rf_importances: list[dict[str, Any]] = []

    for key, est in estimators.items():
        pipe = Pipeline([("preprocessor", _build_extended_preprocessor()), ("classifier", est)])
        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={"acc": "accuracy", "f1": "f1", "roc_auc": "roc_auc"},
        )
        pipe.fit(X_train, y_train)
        pipelines[key] = pipe

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        confusion_matrices[key] = cm.tolist()

        row = {
            "model_key": key,
            "model_name": EXTENDED_CLF_NAMES[key],
            "cv_accuracy_mean": round(float(np.mean(cv_scores["test_acc"])), 4),
            "cv_f1_mean": round(float(np.mean(cv_scores["test_f1"])), 4),
            "cv_roc_auc_mean": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "test_recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "test_f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        }
        metrics_rows.append(row)

        artifact_path = models_dir / f"extended_clf_{key}.joblib"
        joblib.dump(pipe, artifact_path)

        if key == "random_forest":
            feat_names = [
                n.replace("num__", "").replace("cat__", "")
                for n in pipe.named_steps["preprocessor"].get_feature_names_out()
            ]
            imps = pipe.named_steps["classifier"].feature_importances_
            rf_importances = sorted(
                [{"feature": f, "importance": round(float(v), 4)} for f, v in zip(feat_names, imps)],
                key=lambda d: -d["importance"],
            )[:15]

    best_row = sorted(
        metrics_rows, key=lambda r: (-r["cv_roc_auc_mean"], -r["cv_f1_mean"])
    )[0]

    payload = {
        "best_model_key": best_row["model_key"],
        "best_model_name": best_row["model_name"],
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "features": EXTENDED_NUMERIC_FEATURES + EXTENDED_CATEGORICAL_FEATURES,
        "excluded_features": FORBIDDEN_EXTENDED_FIELDS,
        "metrics": metrics_rows,
        "confusion_matrices": confusion_matrices,
        "rf_top_importances": rf_importances,
    }
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Record run in SQLite model_metadata if DB exists
    if db_path.exists():
        vid = get_active_version_id(db_path=db_path)
        with sqlite_transaction(db_path=db_path) as conn:
            for r in metrics_rows:
                conn.execute(
                    """
                    INSERT INTO model_metadata (
                        model_task, model_name, dataset_version_id, metrics_json, artifact_path, is_default
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "classification",
                        r["model_name"],
                        vid,
                        json.dumps(r),
                        str(models_dir / f"extended_clf_{r['model_key']}.joblib"),
                        1 if r["model_key"] == best_row["model_key"] else 0,
                    ),
                )
        log_audit_event(
            "ml",
            "train_extended_classifiers",
            {"best_model": best_row["model_key"], "train_size": len(X_train)},
            status="SUCCESS",
            db_path=db_path,
        )

    return payload


def predict_extended_placement(
    student_data: dict[str, Any],
    model_key: str | None = None,
    models_dir: Path = MODELS_DIR,
    metadata_path: Path = EXTENDED_CLF_METADATA_PATH,
) -> dict[str, Any]:
    """Predict placement outcome and probabilities for a 21-schema student profile."""
    for bad in FORBIDDEN_EXTENDED_FIELDS:
        if bad in student_data:
            raise ValueError(f"Forbidden leakage/ID field in input: {bad!r}")

    missing = [f for f in EXTENDED_INPUT_FIELDS if f not in student_data]
    if missing:
        raise ValueError(f"Missing required student input field(s): {missing}")

    if model_key is None and metadata_path.exists():
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        model_key = meta.get("best_model_key", "logistic_regression")
    model_key = model_key or "logistic_regression"

    if model_key not in EXTENDED_CLF_NAMES:
        raise ValueError(f"Unknown model_key: {model_key!r}")

    artifact = models_dir / f"extended_clf_{model_key}.joblib"
    if not artifact.exists():
        raise FileNotFoundError(f"Saved extended classifier not found: {artifact}")

    pipe = joblib.load(artifact)
    df_in = engineer_extended_features(pd.DataFrame([student_data]))
    code = int(pipe.predict(df_in)[0])
    probs = pipe.predict_proba(df_in)[0]

    return {
        "predicted_status": "Placed" if code == 1 else "Not Placed",
        "probability_placed": round(float(probs[1]), 4),
        "probability_not_placed": round(float(probs[0]), 4),
        "model_key": model_key,
        "model_name": EXTENDED_CLF_NAMES[model_key],
    }
