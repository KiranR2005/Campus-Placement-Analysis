"""
Unit and integration tests for Project 1 Streamlit Dashboard (dashboard/).

Tests module imports, CSV data loading, MySQL unavailable fallback, KPI
calculations, missing-salary exclusion, Plotly chart generation, saved ML
metadata loading, and prediction integration without modifying datasets.
"""

from __future__ import annotations

import importlib
import unittest

import plotly.graph_objects as go

from dashboard.components.charts import (
    build_academic_distribution_chart,
    build_academic_means_bar_chart,
    build_categorical_placement_chart,
    build_confusion_matrix_heatmap,
    build_correlation_heatmap,
    build_ml_metrics_chart,
    build_placement_donut_chart,
    build_salary_by_group_box,
    build_salary_histogram,
)
from dashboard.components.data_loader import (
    compute_overview_kpis,
    load_dashboard_data,
    load_model_metadata,
)
from src.analytics.eda import get_correlation_matrix, get_placement_distribution
from src.ml.predict import PredictionInputError, predict_placement


SAMPLE_STUDENT = {
    "ssc_p": 78.0,
    "hsc_p": 75.0,
    "degree_p": 72.0,
    "etest_p": 82.0,
    "mba_p": 65.0,
    "gender": "M",
    "ssc_b": "Central",
    "hsc_b": "Central",
    "hsc_s": "Commerce",
    "degree_t": "Comm&Mgmt",
    "workex": "Yes",
    "specialisation": "Mkt&Fin",
}


class TestDashboardModulesAndLogic(unittest.TestCase):
    """Verify dashboard modules, data/MySQL fallback, charts, and ML integration."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.data_ctx = load_dashboard_data(prefer_mysql=False)
        cls.metadata = load_model_metadata()

    def test_dashboard_modules_import_cleanly(self) -> None:
        modules = [
            "dashboard.app",
            "dashboard.components.data_loader",
            "dashboard.components.theme",
            "dashboard.components.charts",
            "dashboard.pages.project_overview",
            "dashboard.pages.placement_analytics",
            "dashboard.pages.student_demographics",
            "dashboard.pages.academic_performance",
            "dashboard.pages.work_experience",
            "dashboard.pages.salary_analysis",
            "dashboard.pages.ml_comparison",
            "dashboard.pages.placement_prediction",
            "dashboard.pages.about_project",
        ]
        for mod_name in modules:
            mod = importlib.import_module(mod_name)
            self.assertIsNotNone(mod)

    def test_data_loading_and_mysql_missing_fallback(self) -> None:
        # Default CSV load
        self.assertEqual(self.data_ctx.df.shape, (215, 14))
        self.assertIn("Cleaned CSV", self.data_ctx.data_source)

        # Requesting MySQL when unavailable must gracefully fall back to CSV
        fallback_ctx = load_dashboard_data(prefer_mysql=True)
        self.assertEqual(fallback_ctx.df.shape, (215, 14))
        if not fallback_ctx.mysql_available:
            self.assertIn("Cleaned CSV", fallback_ctx.data_source)
            self.assertIsNone(fallback_ctx.sql_results)

    def test_kpi_calculations_and_missing_salary_handling(self) -> None:
        kpis = compute_overview_kpis(self.data_ctx.df)
        self.assertEqual(kpis["total_students"], 215)
        self.assertEqual(kpis["placed_students"], 148)
        self.assertEqual(kpis["not_placed_students"], 67)
        self.assertEqual(kpis["placement_percentage"], 68.84)

        salary_summary = kpis["salary_summary"]
        self.assertEqual(salary_summary["placed_count"], 148)
        self.assertEqual(salary_summary["excluded_not_placed_count"], 67)
        self.assertEqual(salary_summary["min"], 200000.0)
        self.assertEqual(salary_summary["max"], 940000.0)
        self.assertEqual(salary_summary["median"], 265000.0)
        self.assertAlmostEqual(salary_summary["mean"], 288655.41, places=2)

    def test_model_comparison_metadata(self) -> None:
        self.assertEqual(self.metadata["best_model_key"], "logistic_regression")
        self.assertEqual(self.metadata["best_model_name"], "Logistic Regression")
        self.assertEqual(self.metadata["train_size"], 172)
        self.assertEqual(self.metadata["test_size"], 43)
        self.assertEqual(len(self.metadata["metrics"]), 3)
        self.assertEqual(
            set(self.metadata["confusion_matrices"].keys()),
            {"logistic_regression", "decision_tree", "random_forest"},
        )

    def test_plotly_chart_builders_return_figures(self) -> None:
        df = self.data_ctx.df
        placed_df = df[df["status"] == "Placed"].copy()
        kpis = compute_overview_kpis(df)

        import pandas as pd

        figs = [
            build_placement_donut_chart(get_placement_distribution(df)),
            build_categorical_placement_chart(df, "gender", "Gender vs Placement"),
            build_academic_distribution_chart(df, "ssc_p"),
            build_academic_means_bar_chart(df),
            build_correlation_heatmap(get_correlation_matrix(df), "Correlations"),
            build_salary_histogram(placed_df, kpis["salary_summary"]),
            build_salary_by_group_box(placed_df, "specialisation"),
            build_ml_metrics_chart(pd.DataFrame(self.metadata["metrics"])),
            build_confusion_matrix_heatmap(
                self.metadata["confusion_matrices"]["logistic_regression"],
                "Logistic Regression",
            ),
        ]
        for fig in figs:
            self.assertIsInstance(fig, go.Figure)

    def test_prediction_integration_and_invalid_inputs(self) -> None:
        for model_key in ("logistic_regression", "decision_tree", "random_forest"):
            res = predict_placement(SAMPLE_STUDENT, model_name=model_key)
            self.assertEqual(len(res), 1)
            self.assertIn(res[0]["predicted_status"], {"Placed", "Not Placed"})
            self.assertEqual(res[0]["model_key"], model_key)

        with self.assertRaises(PredictionInputError):
            predict_placement(dict(SAMPLE_STUDENT, salary=350000.0))

        with self.assertRaises(PredictionInputError):
            predict_placement(dict(SAMPLE_STUDENT, ssc_p=125.0))

    def test_streamlit_apptest_all_9_pages_render_without_error(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file("dashboard/app.py", default_timeout=25)
        at.run()
        self.assertFalse(at.exception, msg=f"Initial load error: {at.exception}")
        options = list(at.sidebar.radio[0].options)
        self.assertEqual(len(options), 9)

        for page_name in options:
            at.sidebar.radio[0].set_value(page_name).run()
            self.assertFalse(
                at.exception,
                msg=f"Streamlit AppTest error on {page_name}: {at.exception}",
            )
            if page_name == "8. Placement Prediction":
                at.button[0].click().run()
                self.assertFalse(
                    at.exception,
                    msg=f"Prediction submit error: {at.exception}",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
