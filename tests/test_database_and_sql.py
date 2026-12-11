"""
Unit and integration tests for Project 1 MySQL database & SQL analytics modules.

Tests schema/query parsing, credential validation, NULL salary preservation,
idempotent record hashing, and mocked DB execution offline. Live MySQL
connectivity tests run only when mysql-connector-python, .env, and MySQL
Server are configured; otherwise they are skipped explicitly.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd

from src.analytics.sql_analytics import (
    ANALYSIS_QUERIES_PATH,
    load_named_queries,
    run_all_sql_analytics,
)
from src.database.connection import (
    DatabaseConfigError,
    DatabaseDriverError,
    MySQLConfig,
    get_connection,
    load_db_config,
    test_connection as check_mysql_connection,
)
from src.database.create_tables import SCHEMA_SQL_PATH, parse_sql_statements
from src.database.import_data import (
    CLEANED_CSV_PATH,
    INSERT_SQL,
    import_cleaned_data,
    prepare_insert_rows,
)


EXPECTED_QUERY_NAMES = [
    "total_student_count",
    "placed_student_count",
    "not_placed_student_count",
    "overall_placement_percentage",
    "placement_percentage_by_gender",
    "placement_percentage_by_degree_type",
    "placement_percentage_by_specialisation",
    "work_experience_vs_placement",
    "avg_ssc_by_status",
    "avg_hsc_by_status",
    "avg_degree_by_status",
    "avg_etest_by_status",
    "avg_mba_by_status",
    "avg_salary_placed",
    "min_max_salary_placed",
    "salary_distribution_by_specialisation",
]


class TestSQLFilesAndSchema(unittest.TestCase):
    """Verify schema.sql and analysis_queries.sql structure against cleaned CSV."""

    def test_schema_sql_statements(self) -> None:
        sql_text = SCHEMA_SQL_PATH.read_text(encoding="utf-8")
        statements = parse_sql_statements(sql_text)
        self.assertEqual(len(statements), 3)
        self.assertIn("CREATE DATABASE IF NOT EXISTS campus_placement_db", statements[0])
        self.assertIn("USE campus_placement_db", statements[1])
        self.assertIn("CREATE TABLE IF NOT EXISTS student_placements", statements[2])
        self.assertIn("student_id INT AUTO_INCREMENT PRIMARY KEY", statements[2])
        self.assertIn("salary DECIMAL(12, 2) NULL DEFAULT NULL", statements[2])
        self.assertIn("UNIQUE (record_hash)", statements[2])
        self.assertNotIn("sl_no", statements[2])

    def test_analysis_queries_loaded_and_valid(self) -> None:
        queries = load_named_queries(ANALYSIS_QUERIES_PATH)
        self.assertEqual(list(queries.keys()), EXPECTED_QUERY_NAMES)
        for name, sql in queries.items():
            self.assertIn("SELECT", sql.upper(), msg=f"{name} must be a SELECT query")
            self.assertNotIn("sl_no", sql, msg=f"{name} must not reference sl_no")


class TestDatabaseConnectionConfig(unittest.TestCase):
    """Verify credential handling and error paths without leaking passwords."""

    def test_missing_or_placeholder_env_raises_config_error(self) -> None:
        with patch.dict(
            os.environ,
            {
                "MYSQL_HOST": "localhost",
                "MYSQL_PORT": "3306",
                "MYSQL_DATABASE": "campus_placement_db",
                "MYSQL_USER": "your_mysql_username",
                "MYSQL_PASSWORD": "your_mysql_password",
            },
            clear=True,
        ):
            with self.assertRaises(DatabaseConfigError):
                load_db_config(env_path=None)

    def test_valid_env_loads_and_masks_password(self) -> None:
        with patch.dict(
            os.environ,
            {
                "MYSQL_HOST": "127.0.0.1",
                "MYSQL_PORT": "3307",
                "MYSQL_DATABASE": "campus_placement_db",
                "MYSQL_USER": "analyst",
                "MYSQL_PASSWORD": "super_secret_value",
            },
            clear=True,
        ):
            cfg = load_db_config(env_path=None)
            self.assertEqual(cfg.host, "127.0.0.1")
            self.assertEqual(cfg.port, 3307)
            self.assertEqual(cfg.database, "campus_placement_db")
            self.assertEqual(cfg.user, "analyst")
            self.assertNotIn("super_secret_value", repr(cfg))

    def test_missing_driver_raises_clear_error(self) -> None:
        cfg = MySQLConfig(
            host="localhost",
            port=3306,
            database="campus_placement_db",
            user="analyst",
            password="pw",
        )
        with patch.dict(sys.modules, {"mysql": None, "mysql.connector": None}):
            with self.assertRaises(DatabaseDriverError):
                get_connection(config=cfg, include_database=True)

    def test_connection_check_handles_failure_gracefully(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            ok, msg = check_mysql_connection(include_database=False)
            self.assertFalse(ok)
            self.assertTrue(len(msg) > 0)


class TestDataImportAndAnalyticsMocked(unittest.TestCase):
    """Verify NULL salary preservation, parameterized inserts, and analytics."""

    def test_prepare_insert_rows_preserves_null_salaries_and_uniqueness(self) -> None:
        df = pd.read_csv(CLEANED_CSV_PATH)
        rows = prepare_insert_rows(df)
        self.assertEqual(len(rows), 215)

        # Column 12 = status, Column 13 = salary, Column 14 = record_hash
        status_values = [r[12] for r in rows]
        salary_values = [r[13] for r in rows]
        hashes = [r[14] for r in rows]

        self.assertEqual(status_values.count("Placed"), 148)
        self.assertEqual(status_values.count("Not Placed"), 67)
        self.assertEqual(sum(1 for s in salary_values if s is None), 67)
        self.assertTrue(
            all(s is None for st, s in zip(status_values, salary_values) if st == "Not Placed")
        )
        self.assertTrue(
            all(isinstance(s, float) and s > 0 for st, s in zip(status_values, salary_values) if st == "Placed")
        )
        self.assertEqual(len(set(hashes)), 215)
        self.assertIn("INSERT IGNORE INTO student_placements", INSERT_SQL)
        self.assertEqual(INSERT_SQL.count("%s"), 15)

    def test_mocked_import_transaction_and_counts(self) -> None:
        cfg = MySQLConfig("localhost", 3306, "campus_placement_db", "user", "pw")
        mock_cursor = MagicMock()
        mock_cursor.fetchone.side_effect = [
            (0,),               # pre-import COUNT(*)
            (215, 148, 67, 67), # post-import verification stats
        ]
        mock_conn = MagicMock()
        mock_conn.cursor.return_value = mock_cursor

        with patch("src.database.import_data.db_connection_context") as ctx_mock:
            ctx_mock.return_value.__enter__.return_value = mock_conn
            summary = import_cleaned_data(CLEANED_CSV_PATH, config=cfg)

        mock_conn.start_transaction.assert_called_once()
        mock_cursor.executemany.assert_called_once()
        mock_conn.commit.assert_called_once()
        self.assertEqual(summary.db_total_records, 215)
        self.assertEqual(summary.db_placed_count, 148)
        self.assertEqual(summary.db_not_placed_count, 67)
        self.assertEqual(summary.db_null_salary_count, 67)
        self.assertEqual(summary.rows_inserted, 215)
        self.assertEqual(summary.duplicates_skipped, 0)

    def test_mocked_sql_analytics_executes_all_16_queries(self) -> None:
        cfg = MySQLConfig("localhost", 3306, "campus_placement_db", "user", "pw")
        mock_cursor = MagicMock()
        mock_cursor.description = [("metric",)]
        mock_cursor.fetchall.return_value = [(1,)]
        mock_conn = MagicMock()
        mock_conn.cursor.return_value = mock_cursor

        with patch("src.analytics.sql_analytics.db_connection_context") as ctx_mock:
            ctx_mock.return_value.__enter__.return_value = mock_conn
            results = run_all_sql_analytics(ANALYSIS_QUERIES_PATH, config=cfg)

        self.assertEqual(list(results.keys()), EXPECTED_QUERY_NAMES)
        self.assertEqual(mock_cursor.execute.call_count, 16)
        self.assertTrue(all(isinstance(df, pd.DataFrame) for df in results.values()))


class TestLiveMySQLIntegration(unittest.TestCase):
    """Live MySQL checks — skipped cleanly unless driver + .env + server are ready."""

    def test_live_mysql_server_connection(self) -> None:
        ok, msg = check_mysql_connection(include_database=False)
        if not ok:
            self.skipTest(f"Live MySQL unavailable: {msg}")
        self.assertTrue(ok)


if __name__ == "__main__":
    unittest.main(verbosity=2)
