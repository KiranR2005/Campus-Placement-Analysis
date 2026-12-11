"""
Unit and integration tests for Phase 3 (Data Management), Phase 4 (Data Quality),
and Phase 5 (Extended 21-Column Analytics).
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from database.repositories.student_repository import (
    get_active_students_df,
    get_import_history,
    rollback_to_version,
)
from database.sqlite_connection import initialize_sqlite_database
from src.analytics.extended_analytics import compute_all_extended_analytics
from src.data_management.dataset_generator import REQUIRED_21_COLUMNS, SYNTHETIC_CSV_PATH
from src.data_management.manager import (
    apply_column_mapping,
    auto_detect_column_mapping,
    compare_dataset_versions,
    detect_column_types,
    parse_uploaded_csv,
    validate_and_import_mapped_dataset,
)
from src.data_management.quality import assess_data_quality, clean_dataset_non_destructive


class TestPhase3DataManagement(unittest.TestCase):
    """Test CSV parsing, column mapping, validation, import, comparison, and rollback."""

    def test_upload_mapping_import_comparison_and_rollback(self) -> None:
        raw_df = pd.read_csv(SYNTHETIC_CSV_PATH).head(30).copy()
        # Rename a couple columns to test auto-detection + manual mapping
        renamed = raw_df.rename(columns={"branch": "department", "salary_lpa": "package"})
        csv_bytes = renamed.to_csv(index=False).encode("utf-8")

        parsed = parse_uploaded_csv(csv_bytes)
        self.assertEqual(parsed.shape, (30, 21))
        types_df = detect_column_types(parsed)
        self.assertEqual(len(types_df), 21)

        mapping = auto_detect_column_mapping(parsed)
        self.assertEqual(mapping["branch"], "department")
        self.assertEqual(mapping["salary_lpa"], "package")
        mapped = apply_column_mapping(parsed, mapping)
        self.assertEqual(list(mapped.columns), REQUIRED_21_COLUMNS)

        batch2 = pd.read_csv(SYNTHETIC_CSV_PATH).iloc[30:50].copy()

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "dm_test.db"
            initialize_sqlite_database(db_path=db_path)

            res1, q1 = validate_and_import_mapped_dataset(
                mapped, version_label="v1_upload", source_name="u1.csv", is_synthetic=True, db_path=db_path
            )
            self.assertGreaterEqual(q1["quality_score"], 90.0)
            self.assertEqual(res1["rows_inserted"], 30)

            res2, _ = validate_and_import_mapped_dataset(
                batch2, version_label="v2_upload", source_name="u2.csv", is_synthetic=True, db_path=db_path
            )
            self.assertEqual(len(get_active_students_df(db_path=db_path)), 20)

            comp = compare_dataset_versions(res1["version_id"], res2["version_id"], db_path=db_path)
            self.assertEqual(len(comp), 2)

            rollback_to_version(res1["version_id"], db_path=db_path)
            self.assertEqual(len(get_active_students_df(db_path=db_path)), 30)
            self.assertEqual(len(get_import_history(db_path=db_path)), 2)


class TestPhase4DataQuality(unittest.TestCase):
    """Test reproducible quality score, IQR outliers, duplicates, and non-destructive cleaning."""

    def test_quality_score_and_non_destructive_cleaning(self) -> None:
        df = pd.read_csv(SYNTHETIC_CSV_PATH).head(100).copy()
        clean_q = assess_data_quality(df)
        self.assertGreaterEqual(clean_q["quality_score"], 95.0)

        # Introduce duplicates, unexpected nulls, and out-of-range CGPA on a copy
        dirty = pd.concat([df, df.iloc[[0]]], ignore_index=True)
        dirty.loc[1, "cgpa"] = 12.5
        dirty.loc[2, "skills"] = ""
        dirty_q = assess_data_quality(dirty)
        self.assertLess(dirty_q["quality_score"], clean_q["quality_score"])
        self.assertEqual(dirty_q["duplicate_rows"], 1)
        self.assertGreaterEqual(dirty_q["range_violations"], 1)
        self.assertEqual(dirty_q["missing_skills"], 1)

        cleaned, summary = clean_dataset_non_destructive(dirty)
        # Original dirty df unchanged; cleaned drops duplicate row
        self.assertEqual(len(dirty), 101)
        self.assertEqual(len(cleaned), 100)
        self.assertGreater(summary["after"]["quality_score"], summary["before"]["quality_score"])


class TestPhase5ExtendedAnalytics(unittest.TestCase):
    """Test extended analytics on the full 9,000-row dataset."""

    def test_extended_analytics_metrics_on_9000_rows(self) -> None:
        df = pd.read_csv(SYNTHETIC_CSV_PATH)
        out = compute_all_extended_analytics(df)
        kpis = out["kpis"]
        self.assertEqual(kpis["total_students"], 9000)
        self.assertEqual(kpis["placed_students"] + kpis["not_placed_students"], 9000)
        self.assertGreater(kpis["avg_salary_lpa"], 0.0)
        self.assertEqual(len(out["by_branch"]), 6)
        self.assertEqual(len(out["by_college_tier"]), 3)
        self.assertGreater(len(out["skills_summary"]), 5)
        self.assertGreater(len(out["top_companies"]), 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
