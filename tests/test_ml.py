"""
Unit and integration tests for Project 1 Machine Learning modules:
- src/ml/train_models.py
- src/ml/evaluate_models.py
- src/ml/predict.py
- src/preprocessing/ml_preprocessor.py
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.ml.evaluate_models import FIGURES_DIR, evaluate_all_models
from src.ml.predict import (
    PredictionInputError,
    load_trained_pipeline,
    predict_placement,
    validate_student_input,
)
from src.ml.train_models import (
    MODELS_DIR,
    load_ml_dataset,
    split_dataset_for_ml,
    train_and_save_models,
)
from src.preprocessing.ml_preprocessor import FEATURE_COLUMNS, prepare_features_and_target


SAMPLE_HIGH_SCORE_STUDENT = {
    "ssc_p": 82.0,
    "hsc_p": 79.0,
    "degree_p": 76.0,
    "etest_p": 85.0,
    "mba_p": 68.0,
    "gender": "M",
    "ssc_b": "Central",
    "hsc_b": "Central",
    "hsc_s": "Commerce",
    "degree_t": "Comm&Mgmt",
    "workex": "Yes",
    "specialisation": "Mkt&Fin",
}

SAMPLE_LOW_SCORE_STUDENT = {
    "ssc_p": 48.0,
    "hsc_p": 50.0,
    "degree_p": 53.0,
    "etest_p": 55.0,
    "mba_p": 54.0,
    "gender": "F",
    "ssc_b": "Others",
    "hsc_b": "Others",
    "hsc_s": "Arts",
    "degree_t": "Others",
    "workex": "No",
    "specialisation": "Mkt&HR",
}


class TestMachineLearningPipeline(unittest.TestCase):
    """End-to-end verification of ML data prep, training, evaluation, and prediction."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_ml_dataset()

    def test_dataset_loading_and_feature_target_separation(self) -> None:
        self.assertEqual(self.df.shape, (215, 14))
        X, y_labels = prepare_features_and_target(self.df)
        self.assertEqual(X.shape, (215, 12))
        self.assertEqual(list(X.columns), FEATURE_COLUMNS)
        self.assertEqual(y_labels.value_counts().to_dict(), {"Placed": 148, "Not Placed": 67})

    def test_leakage_prevention_blocks_salary_and_sl_no(self) -> None:
        with self.assertRaises(ValueError):
            prepare_features_and_target(self.df, feature_columns=FEATURE_COLUMNS + ["salary"])
        with self.assertRaises(ValueError):
            prepare_features_and_target(self.df, feature_columns=FEATURE_COLUMNS + ["sl_no"])

    def test_stratified_80_20_split_preserves_class_ratio(self) -> None:
        X_train, X_test, y_train, y_test, y_train_labels, y_test_labels = split_dataset_for_ml(
            self.df, test_size=0.2, random_state=42
        )
        self.assertEqual(len(X_train), 172)
        self.assertEqual(len(X_test), 43)
        self.assertEqual(y_train_labels.value_counts().to_dict(), {"Placed": 118, "Not Placed": 54})
        self.assertEqual(y_test_labels.value_counts().to_dict(), {"Placed": 30, "Not Placed": 13})
        self.assertEqual(int(y_train.sum()), 118)
        self.assertEqual(int(y_test.sum()), 30)

    def test_train_evaluate_save_load_in_temp_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            tmp_models = tmp_path / "models"
            tmp_figs = tmp_path / "figures"
            tmp_meta = tmp_models / "model_metadata.json"

            artifacts = train_and_save_models(models_dir=tmp_models)
            self.assertEqual(
                set(artifacts.pipelines.keys()),
                {"logistic_regression", "decision_tree", "random_forest"},
            )
            for key, path in artifacts.model_paths.items():
                self.assertTrue(path.exists(), msg=f"Missing saved pipeline for {key}")

            eval_res = evaluate_all_models(
                artifacts=artifacts,
                models_dir=tmp_models,
                figures_dir=tmp_figs,
                metadata_path=tmp_meta,
            )

            self.assertEqual(len(eval_res.comparison_df), 3)
            for col in (
                "cv_accuracy_mean",
                "cv_f1_mean",
                "cv_roc_auc_mean",
                "test_accuracy",
                "test_precision",
                "test_recall",
                "test_f1",
                "test_roc_auc",
            ):
                self.assertTrue((eval_res.comparison_df[col] > 0.0).all())
                self.assertTrue((eval_res.comparison_df[col] <= 1.0).all())

            for cm in eval_res.confusion_matrices.values():
                self.assertEqual(cm.shape, (2, 2))
                self.assertEqual(int(cm.sum()), 43)

            self.assertTrue(tmp_meta.exists())
            meta = json.loads(tmp_meta.read_text(encoding="utf-8"))
            self.assertIn(meta["best_model_key"], artifacts.pipelines)

            self.assertEqual(len(eval_res.figure_paths), 6)
            for fig_path in eval_res.figure_paths:
                self.assertTrue(fig_path.exists())
                self.assertGreater(fig_path.stat().st_size, 1000)

            # Verify loading and predicting from saved artifacts
            for model_key in ("logistic_regression", "decision_tree", "random_forest"):
                pipeline, loaded_key = load_trained_pipeline(model_key, models_dir=tmp_models)
                self.assertEqual(loaded_key, model_key)
                self.assertIn("preprocessor", pipeline.named_steps)

                preds = predict_placement(
                    [SAMPLE_HIGH_SCORE_STUDENT, SAMPLE_LOW_SCORE_STUDENT],
                    model_name=model_key,
                    models_dir=tmp_models,
                )
                self.assertEqual(len(preds), 2)
                for pred in preds:
                    self.assertIn(pred["predicted_status"], {"Placed", "Not Placed"})
                    self.assertIsNotNone(pred["probability_placed"])
                    self.assertIsNotNone(pred["probability_not_placed"])
                    self.assertAlmostEqual(
                        pred["probability_placed"] + pred["probability_not_placed"],
                        1.0,
                        places=3,
                    )

    def test_saved_project_models_and_figures_exist(self) -> None:
        for key in ("logistic_regression", "decision_tree", "random_forest"):
            self.assertTrue((MODELS_DIR / f"{key}_pipeline.joblib").exists())
        self.assertTrue((MODELS_DIR / "model_metadata.json").exists())

        expected_ml_figs = [
            "14_ml_accuracy_comparison.png",
            "15_ml_precision_recall_f1_comparison.png",
            "16_ml_confusion_matrices.png",
            "17_ml_roc_curves.png",
            "18_ml_random_forest_feature_importance.png",
            "19_ml_decision_tree_visualization.png",
        ]
        for fname in expected_ml_figs:
            self.assertTrue((FIGURES_DIR / fname).exists(), msg=f"Missing {fname}")

        preds = predict_placement(SAMPLE_HIGH_SCORE_STUDENT)
        self.assertEqual(len(preds), 1)
        self.assertIn(preds[0]["predicted_status"], {"Placed", "Not Placed"})

    def test_invalid_prediction_inputs_rejected(self) -> None:
        # 1. Salary leakage input must fail
        with_salary = dict(SAMPLE_HIGH_SCORE_STUDENT, salary=300000.0)
        with self.assertRaises(PredictionInputError):
            validate_student_input(with_salary)

        # 2. Missing required column must fail
        missing_col = dict(SAMPLE_HIGH_SCORE_STUDENT)
        del missing_col["degree_p"]
        with self.assertRaises(PredictionInputError):
            validate_student_input(missing_col)

        # 3. Out-of-range percentage must fail
        bad_pct = dict(SAMPLE_HIGH_SCORE_STUDENT, ssc_p=110.0)
        with self.assertRaises(PredictionInputError):
            validate_student_input(bad_pct)

        # 4. Non-numeric percentage must fail
        bad_type = dict(SAMPLE_HIGH_SCORE_STUDENT, mba_p="not_a_number")
        with self.assertRaises(PredictionInputError):
            validate_student_input(bad_type)

        # 5. Unexpected category under strict validation must fail
        bad_cat = dict(SAMPLE_HIGH_SCORE_STUDENT, workex="Maybe")
        with self.assertRaises(PredictionInputError):
            validate_student_input(bad_cat, strict_categories=True)

        # 6. Unknown model key must fail
        with self.assertRaises(PredictionInputError):
            load_trained_pipeline("xgboost_nonexistent")


if __name__ == "__main__":
    unittest.main(verbosity=2)
