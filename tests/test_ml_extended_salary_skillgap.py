"""
Tests for Phase 6 (Extended Placement Classification), Phase 7 (Salary Regression),
and Phase 8 (Skill Gap Analysis).
"""

from __future__ import annotations

import json
import unittest

import pandas as pd

from src.data_management.dataset_generator import SYNTHETIC_CSV_PATH
from src.ml.extended_classification import (
    EXTENDED_CLF_METADATA_PATH,
    predict_extended_placement,
)
from src.ml.salary_evaluate import SALARY_METADATA_PATH, SALARY_REPORT_PATH
from src.ml.salary_predict import predict_salary_package
from src.ml.salary_train import prepare_placed_salary_data
from src.skill_gap.analyzer import (
    SKILL_GAP_REPORT_PATH,
    analyze_student_skill_gap,
    compare_student_progress,
    compute_cohort_skill_gap_summary,
)


SAMPLE_PROFILE = {
    "cgpa": 8.3,
    "ssc_p": 84.0,
    "hsc_p": 82.0,
    "coding_score": 84.0,
    "communication_score": 83.0,
    "aptitude_score": 90.0,
    "resume_score": 81.0,
    "backlogs": 0,
    "internships": 2,
    "projects": 4,
    "skills": "Python, SQL, DSA, Git",
    "gender": "M",
    "branch": "CSE",
    "college_tier": "Tier 2",
    "target_role": "Software Engineer",
}


class TestPhase6ExtendedClassification(unittest.TestCase):
    """Verify extended 21-schema placement classifiers and leakage guards."""

    def test_metadata_and_prediction_all_models(self) -> None:
        self.assertTrue(EXTENDED_CLF_METADATA_PATH.exists())
        meta = json.loads(EXTENDED_CLF_METADATA_PATH.read_text(encoding="utf-8"))
        self.assertEqual(meta["train_size"], 7200)
        self.assertEqual(meta["test_size"], 1800)
        self.assertEqual(len(meta["metrics"]), 3)

        for key in ("logistic_regression", "decision_tree", "random_forest"):
            pred = predict_extended_placement(SAMPLE_PROFILE, model_key=key)
            self.assertIn(pred["predicted_status"], {"Placed", "Not Placed"})
            self.assertAlmostEqual(
                pred["probability_placed"] + pred["probability_not_placed"], 1.0, places=3
            )

    def test_rejects_leakage_fields(self) -> None:
        for bad_col in ("salary_lpa", "company_name", "placement_status", "student_id"):
            bad = dict(SAMPLE_PROFILE, **{bad_col: "invalid_leak"})
            with self.assertRaises(ValueError):
                predict_extended_placement(bad)


class TestPhase7SalaryRegression(unittest.TestCase):
    """Verify placed-only salary regression models, metrics, and predictions."""

    def test_salary_training_excludes_not_placed(self) -> None:
        df = pd.read_csv(SYNTHETIC_CSV_PATH)
        X, y = prepare_placed_salary_data(df)
        self.assertEqual(len(X), int((df["placement_status"] == "Placed").sum()))
        self.assertTrue((y > 0.0).all())

    def test_salary_metadata_report_and_prediction(self) -> None:
        self.assertTrue(SALARY_METADATA_PATH.exists())
        self.assertTrue(SALARY_REPORT_PATH.exists())
        meta = json.loads(SALARY_METADATA_PATH.read_text(encoding="utf-8"))
        self.assertEqual(len(meta["metrics"]), 3)

        for key in ("linear_regression", "decision_tree_regressor", "random_forest_regressor"):
            pred = predict_salary_package(SAMPLE_PROFILE, model_key=key)
            self.assertGreaterEqual(pred["estimated_salary_lpa"], 3.0)
            self.assertLessEqual(pred["range_low_lpa"], pred["estimated_salary_lpa"])
            self.assertGreaterEqual(pred["range_high_lpa"], pred["estimated_salary_lpa"])

    def test_salary_predict_blocks_leakage_inputs(self) -> None:
        with self.assertRaises(ValueError):
            predict_salary_package(dict(SAMPLE_PROFILE, company_type="Top Tech"))


class TestPhase8SkillGapAnalysis(unittest.TestCase):
    """Verify skill gap coverage, empty-skill handling, benchmarks, and progress tracking."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.df = pd.read_csv(SYNTHETIC_CSV_PATH)

    def test_skill_gap_and_empty_skills_never_invented(self) -> None:
        self.assertTrue(SKILL_GAP_REPORT_PATH.exists())
        res = analyze_student_skill_gap(SAMPLE_PROFILE, self.df)
        self.assertEqual(res["matched_skills"], ["Python", "DSA", "SQL", "Git"])
        self.assertEqual(res["missing_skills"], ["Java", "System Design", "REST API"])
        self.assertGreater(res["readiness_score"], 0.0)

        empty_prof = dict(SAMPLE_PROFILE, skills="")
        empty_res = analyze_student_skill_gap(empty_prof, self.df)
        self.assertEqual(empty_res["matched_skills"], [])
        self.assertEqual(empty_res["skill_coverage_pct"], 0.0)

    def test_progress_tracking_and_cohort_summary(self) -> None:
        after_prof = dict(SAMPLE_PROFILE, skills="Python, SQL, DSA, Git, Java, System Design")
        prog = compare_student_progress(SAMPLE_PROFILE, after_prof, self.df)
        self.assertGreater(prog["readiness_gain"], 0.0)
        self.assertEqual(prog["skills_acquired"], ["Java", "System Design"])

        cohort = compute_cohort_skill_gap_summary(self.df)
        self.assertEqual(len(cohort), 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
