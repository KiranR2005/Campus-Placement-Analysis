"""
Salary Prediction Inference Module (Phase 7).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.ml.extended_classification import EXTENDED_INPUT_FIELDS, engineer_extended_features
from src.ml.salary_evaluate import SALARY_METADATA_PATH
from src.ml.salary_train import FORBIDDEN_SALARY_PREDICTORS, MODELS_DIR, SALARY_MODEL_NAMES


def predict_salary_package(
    student_data: dict[str, Any],
    model_key: str | None = None,
    models_dir: Path = MODELS_DIR,
    metadata_path: Path = SALARY_METADATA_PATH,
) -> dict[str, Any]:
    """Predict expected salary (LPA) and uncertainty range for a candidate profile."""
    for bad in FORBIDDEN_SALARY_PREDICTORS:
        if bad in student_data:
            raise ValueError(f"Forbidden leakage/post-offer field in salary prediction input: {bad!r}")

    missing = [f for f in EXTENDED_INPUT_FIELDS if f not in student_data]
    if missing:
        raise ValueError(f"Missing required salary input field(s): {missing}")

    rmse_band = 2.5
    if metadata_path.exists():
        meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        if model_key is None:
            model_key = meta.get("best_model_key", "random_forest_regressor")
        for row in meta.get("metrics", []):
            if row["model_key"] == model_key:
                rmse_band = float(row.get("test_rmse", 2.5))
                break

    model_key = model_key or "random_forest_regressor"
    if model_key not in SALARY_MODEL_NAMES:
        raise ValueError(f"Unknown salary model key: {model_key!r}")

    artifact = models_dir / f"salary_{model_key}_pipeline.joblib"
    if not artifact.exists():
        raise FileNotFoundError(f"Saved salary regression pipeline not found: {artifact}")

    pipe = joblib.load(artifact)
    df_in = engineer_extended_features(pd.DataFrame([student_data]))
    estimated = max(3.0, float(pipe.predict(df_in)[0]))
    low_lpa = max(3.0, round(estimated - 0.8 * rmse_band, 2))
    high_lpa = round(estimated + 0.8 * rmse_band, 2)

    return {
        "estimated_salary_lpa": round(estimated, 2),
        "range_low_lpa": low_lpa,
        "range_high_lpa": high_lpa,
        "model_key": model_key,
        "model_name": SALARY_MODEL_NAMES[model_key],
    }
