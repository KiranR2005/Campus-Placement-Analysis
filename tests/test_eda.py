"""
Unit tests for Project 1 Exploratory Data Analysis (src/analytics/eda.py).
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.analytics.eda import (
    FIGURES_DIR,
    compute_statistical_comparisons,
    generate_all_eda_figures,
    get_correlation_matrix,
    get_dataset_overview,
    get_missing_value_analysis,
    get_placement_distribution,
    get_placement_rate_by_category,
    get_salary_analysis_placed,
    load_cleaned_data,
)


class TestEDAAnalytics(unittest.TestCase):
    """Verify EDA calculations, salary exclusion rules, and 13 figure outputs."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.df = load_cleaned_data()

    def test_dataset_overview_and_placement_counts(self) -> None:
        overview = get_dataset_overview(self.df)
        self.assertEqual(overview["rows"], 215)
        self.assertEqual(overview["columns"], 14)
        self.assertEqual(overview["duplicate_rows"], 0)

        dist = get_placement_distribution(self.df)
        counts = dict(zip(dist["status"], dist["count"]))
        self.assertEqual(counts["Placed"], 148)
        self.assertEqual(counts["Not Placed"], 67)

    def test_missing_values_only_in_salary(self) -> None:
        missing = get_missing_value_analysis(self.df)
        self.assertEqual(int(missing.loc["salary", "missing_count"]), 67)
        non_salary_missing = missing.drop(index=["salary"])["missing_count"].sum()
        self.assertEqual(int(non_salary_missing), 0)

    def test_salary_analysis_excludes_not_placed(self) -> None:
        salary_info = get_salary_analysis_placed(self.df)
        summary = salary_info["summary"]
        self.assertEqual(summary["placed_count"], 148)
        self.assertEqual(summary["excluded_not_placed_count"], 67)
        self.assertGreater(summary["min"], 0.0)
        self.assertGreater(summary["mean"], summary["min"])

    def test_correlation_matrices_separate_all_vs_placed_salary(self) -> None:
        corr_all = get_correlation_matrix(self.df, include_salary_for_placed=False)
        self.assertNotIn("salary", corr_all.columns)
        self.assertEqual(corr_all.shape, (5, 5))

        corr_placed = get_correlation_matrix(self.df, include_salary_for_placed=True)
        self.assertIn("salary", corr_placed.columns)
        self.assertEqual(corr_placed.shape, (6, 6))

    def test_categorical_placement_rates_sum_to_215(self) -> None:
        for col in ("gender", "workex", "degree_t", "specialisation"):
            rate_df = get_placement_rate_by_category(self.df, col)
            self.assertEqual(int(rate_df["total_students"].sum()), 215)
            self.assertEqual(int(rate_df["placed"].sum()), 148)
            self.assertEqual(int(rate_df["not_placed"].sum()), 67)

    def test_statistical_comparisons_computed(self) -> None:
        tests = compute_statistical_comparisons(self.df)
        self.assertEqual(len(tests["numerical_tests"]), 5)
        self.assertEqual(len(tests["categorical_tests"]), 7)

    def test_generate_all_13_figures_to_temp_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            paths = generate_all_eda_figures(self.df, figures_dir=Path(tmp_dir))
            self.assertEqual(len(paths), 13)
            for p in paths:
                self.assertTrue(p.exists(), msg=f"Missing generated figure: {p}")
                self.assertGreater(p.stat().st_size, 1000)

    def test_reports_figures_directory_has_13_eda_figures(self) -> None:
        expected_eda_figures = [
            "01_overall_placement_distribution.png",
            "02_gender_vs_placement.png",
            "03_ssc_p_by_placement.png",
            "04_hsc_p_by_placement.png",
            "05_degree_p_by_placement.png",
            "06_etest_p_vs_placement.png",
            "07_mba_p_vs_placement.png",
            "08_workex_vs_placement.png",
            "09_degree_t_vs_placement.png",
            "10_specialisation_vs_placement.png",
            "11_numerical_correlation_heatmap.png",
            "12_salary_distribution_placed.png",
            "13_avg_academic_percentages_by_status.png",
        ]
        for fname in expected_eda_figures:
            fig_path = FIGURES_DIR / fname
            self.assertTrue(fig_path.exists(), msg=f"Missing EDA figure: {fig_path}")
            self.assertGreater(fig_path.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
