"""
Tests for Phase 1 (9,000x21 Synthetic Dataset & Dictionary) and Phase 2 (SQLite DB).
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from database.backup import backup_sqlite_database, restore_sqlite_database
from database.repositories.student_repository import (
    get_active_students_df,
    get_import_history,
    import_dataset_version,
    list_dataset_versions,
    rollback_to_version,
)
from database.sqlite_connection import (
    DEFAULT_SQLITE_DB_PATH,
    ReadOnlySQLValidationError,
    check_sqlite_health,
    execute_readonly_sql,
    initialize_sqlite_database,
)
from src.data_management.dataset_generator import (
    DATA_DICTIONARY_PATH,
    FOUNDATION_REPORT_PATH,
    REQUIRED_21_COLUMNS,
    SYNTHETIC_CSV_PATH,
)


class TestPhase1DatasetFoundation(unittest.TestCase):
    """Verify the 9,000-row x 21-attribute dataset, dictionary, and original preservation."""

    def test_synthetic_dataset_and_dictionary_valid(self) -> None:
        self.assertTrue(SYNTHETIC_CSV_PATH.exists())
        self.assertTrue(DATA_DICTIONARY_PATH.exists())
        self.assertTrue(FOUNDATION_REPORT_PATH.exists())

        df = pd.read_csv(SYNTHETIC_CSV_PATH)
        self.assertEqual(df.shape, (9000, 21))
        self.assertEqual(list(df.columns), REQUIRED_21_COLUMNS)
        self.assertEqual(int(df.duplicated().sum()), 0)
        self.assertEqual(df["student_id"].nunique(), 9000)

        placed = df[df["placement_status"] == "Placed"]
        not_placed = df[df["placement_status"] == "Not Placed"]
        self.assertEqual(int(placed["salary_lpa"].isna().sum()), 0)
        self.assertEqual(int(not_placed["salary_lpa"].notna().sum()), 0)

        dictionary = json.loads(DATA_DICTIONARY_PATH.read_text(encoding="utf-8"))
        self.assertTrue(dictionary["is_synthetic"])
        self.assertEqual(dictionary["row_count"], 9000)
        self.assertEqual(dictionary["column_count"], 21)


class TestPhase2SQLiteDatabase(unittest.TestCase):
    """Verify SQLite schema, import, idempotency, read-only SQL Lab, rollback, and backup."""

    def test_live_seeded_sqlite_database_counts(self) -> None:
        health = check_sqlite_health(DEFAULT_SQLITE_DB_PATH)
        self.assertTrue(health["healthy"], msg=health)
        self.assertEqual(health["table_counts"]["student_records"], 9000)

        df = execute_readonly_sql(
            "SELECT placement_status, COUNT(*) AS cnt FROM student_records GROUP BY placement_status",
            db_path=DEFAULT_SQLITE_DB_PATH,
        )
        counts = dict(zip(df["placement_status"], df["cnt"]))
        self.assertEqual(sum(counts.values()), 9000)

    def test_readonly_sql_lab_blocks_destructive_statements(self) -> None:
        for bad_sql in (
            "DROP TABLE student_records",
            "DELETE FROM student_records",
            "UPDATE student_records SET cgpa = 10",
            "INSERT INTO audit_events (category, action) VALUES ('x', 'y')",
            "SELECT * FROM student_records; DROP TABLE student_records",
            "",
        ):
            with self.assertRaises(ReadOnlySQLValidationError):
                execute_readonly_sql(bad_sql, db_path=DEFAULT_SQLITE_DB_PATH)

    def test_isolated_import_versioning_rollback_and_backup_restore(self) -> None:
        sample_df = pd.read_csv(SYNTHETIC_CSV_PATH).head(25).copy()
        sample_df_v2 = pd.read_csv(SYNTHETIC_CSV_PATH).iloc[25:40].copy()

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            db_path = tmp_path / "test.db"
            initialize_sqlite_database(db_path=db_path)

            res1 = import_dataset_version(
                sample_df,
                version_label="v1_test",
                source_name="batch1.csv",
                is_synthetic=True,
                db_path=db_path,
            )
            self.assertEqual(res1["rows_inserted"], 25)

            # Duplicate re-import must skip all rows safely
            res1_dup = import_dataset_version(
                sample_df,
                version_label="v1_test",
                source_name="batch1.csv",
                is_synthetic=True,
                db_path=db_path,
            )
            self.assertEqual(res1_dup["rows_inserted"], 0)
            self.assertEqual(res1_dup["duplicates_skipped"], 25)

            # Import second version and verify active switch + rollback
            res2 = import_dataset_version(
                sample_df_v2,
                version_label="v2_test",
                source_name="batch2.csv",
                is_synthetic=True,
                db_path=db_path,
            )
            self.assertEqual(len(get_active_students_df(db_path=db_path)), 15)

            rollback_to_version(res1["version_id"], db_path=db_path)
            self.assertEqual(len(get_active_students_df(db_path=db_path)), 25)

            versions = list_dataset_versions(db_path=db_path)
            history = get_import_history(db_path=db_path)
            self.assertEqual(len(versions), 2)
            self.assertEqual(len(history), 3)

            # Backup & restore round trip
            bkp = backup_sqlite_database(db_path=db_path, backup_dir=tmp_path / "backups")
            restored_db = tmp_path / "restored.db"
            restore_sqlite_database(Path(bkp["backup_path"]), target_db_path=restored_db)
            self.assertEqual(len(get_active_students_df(db_path=restored_db)), 25)


if __name__ == "__main__":
    unittest.main(verbosity=2)
