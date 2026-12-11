"""
Salary Regression Evaluation & Report Generation Module (Phase 7).

Evaluates Linear Regression, Decision Tree Regressor, and Random Forest Regressor
using R-squared, MAE, RMSE, and 5-fold cross-validation on training data.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate

from database.repositories.student_repository import get_active_version_id, log_audit_event
from database.sqlite_connection import DEFAULT_SQLITE_DB_PATH, sqlite_transaction
from src.ml.salary_train import (
    MODELS_DIR,
    PROJECT_ROOT,
    SALARY_MODEL_NAMES,
    SalaryTrainingArtifacts,
    build_salary_pipeline,
    get_salary_regressors,
    train_and_save_salary_models,
)


SALARY_METADATA_PATH = MODELS_DIR / "salary_metadata.json"
SALARY_REPORT_PATH = PROJECT_ROOT / "reports" / "salary_prediction_report.md"


def evaluate_salary_models(
    artifacts: SalaryTrainingArtifacts | None = None,
    models_dir: Path = MODELS_DIR,
    metadata_path: Path = SALARY_METADATA_PATH,
    report_path: Path = SALARY_REPORT_PATH,
    db_path: Path = DEFAULT_SQLITE_DB_PATH,
    random_state: int = 42,
) -> dict[str, Any]:
    """Evaluate all 3 salary regression models and persist metadata + report."""
    art = artifacts if artifacts is not None else train_and_save_salary_models(models_dir=models_dir, db_path=db_path)

    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    fresh_regressors = get_salary_regressors(random_state=random_state)

    rows: list[dict[str, Any]] = []
    for key, pipe in art.pipelines.items():
        fresh_pipe = build_salary_pipeline(fresh_regressors[key])
        cv_out = cross_validate(
            fresh_pipe,
            art.X_train,
            art.y_train,
            cv=cv,
            scoring={
                "r2": "r2",
                "neg_mae": "neg_mean_absolute_error",
                "neg_rmse": "neg_root_mean_squared_error",
            },
        )
        y_pred_test = pipe.predict(art.X_test)
        y_pred_train = pipe.predict(art.X_train)

        test_r2 = float(r2_score(art.y_test, y_pred_test))
        test_mae = float(mean_absolute_error(art.y_test, y_pred_test))
        test_rmse = float(math.sqrt(mean_squared_error(art.y_test, y_pred_test)))
        train_r2 = float(r2_score(art.y_train, y_pred_train))

        rows.append(
            {
                "model_key": key,
                "model_name": SALARY_MODEL_NAMES[key],
                "train_r2": round(train_r2, 4),
                "cv_r2_mean": round(float(np.mean(cv_out["test_r2"])), 4),
                "cv_mae_mean": round(float(-np.mean(cv_out["test_neg_mae"])), 4),
                "cv_rmse_mean": round(float(-np.mean(cv_out["test_neg_rmse"])), 4),
                "test_r2": round(test_r2, 4),
                "test_mae": round(test_mae, 4),
                "test_rmse": round(test_rmse, 4),
            }
        )

    best_row = sorted(rows, key=lambda r: (-r["cv_r2_mean"], r["cv_rmse_mean"]))[0]
    payload = {
        "best_model_key": best_row["model_key"],
        "best_model_name": best_row["model_name"],
        "train_size": int(len(art.X_train)),
        "test_size": int(len(art.X_test)),
        "target": "salary_lpa",
        "metrics": rows,
        "model_files": {k: p.name for k, p in art.model_paths.items()},
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if db_path.exists():
        vid = get_active_version_id(db_path=db_path)
        with sqlite_transaction(db_path=db_path) as conn:
            for r in rows:
                conn.execute(
                    """
                    INSERT INTO model_metadata (
                        model_task, model_name, dataset_version_id, metrics_json, artifact_path, is_default
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "regression",
                        r["model_name"],
                        vid,
                        json.dumps(r),
                        str(art.model_paths[r["model_key"]]),
                        1 if r["model_key"] == best_row["model_key"] else 0,
                    ),
                )
        log_audit_event(
            "ml",
            "train_salary_regressors",
            {"best_model": best_row["model_key"], "test_r2": best_row["test_r2"]},
            status="SUCCESS",
            db_path=db_path,
        )

    _write_salary_report(payload, report_path=report_path)
    return payload


def _write_salary_report(payload: dict[str, Any], report_path: Path) -> None:
    lines = [
        "# Salary Regression Report (Phase 7)",
        "",
        f"**Target:** `salary_lpa` (Placed records only: `n_train = {payload['train_size']}`, `n_test = {payload['test_size']}`)  ",
        f"**Selected Best Regressor (by 5-Fold Train CV $R^2$):** **{payload['best_model_name']}**  ",
        "**Skewness Handling:** `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)`  ",
        "**Leakage Prevention:** Trained strictly without `student_id`, `placement_status`, `company_name`, `company_type`, or `salary_lpa` as predictors.",
        "",
        "---",
        "",
        "## 1. Regression Model Comparison",
        "",
        "| Model | Train $R^2$ | 5-Fold CV $R^2$ | 5-Fold CV MAE (LPA) | 5-Fold CV RMSE (LPA) | Test $R^2$ | Test MAE (LPA) | Test RMSE (LPA) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in payload["metrics"]:
        lines.append(
            f"| {r['model_name']} | {r['train_r2']:.4f} | {r['cv_r2_mean']:.4f} | "
            f"{r['cv_mae_mean']:.4f} | {r['cv_rmse_mean']:.4f} | {r['test_r2']:.4f} | "
            f"{r['test_mae']:.4f} | {r['test_rmse']:.4f} |"
        )
    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. Limitations & Uncertainty",
            "",
            "1. Pre-offer student attributes do not capture recruiter company tier, negotiation, or market cycle shifts at offer time, leaving substantial residual salary variance (reflected in MAE/RMSE).",
            "2. Models are trained on synthetic data matching the specification schema and provide indicative ranges rather than guaranteed compensation.",
        ]
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    res = evaluate_salary_models()
    print("Salary regression complete:", res["best_model_name"], res["metrics"])
