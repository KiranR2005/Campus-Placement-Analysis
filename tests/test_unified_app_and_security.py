"""
Phase 15 & 16 End-to-End Application, Security, and Artifact Validation Tests.

Verifies all 16 pages of unified main.py via Streamlit AppTest, security
controls (SQLi, secret leaks, approval gates, upload limits), and all
notebooks, JSONs, and persisted ML artifacts.
"""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from database.sqlite_connection import DEFAULT_SQLITE_DB_PATH, ReadOnlySQLValidationError, execute_readonly_sql
from src.ai.agentic_workspace import execute_agent_tool
from src.data_management.manager import parse_uploaded_csv


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestUnifiedAppEndToEnd(unittest.TestCase):
    """Smoke test all 16 sections of root main.py via Streamlit AppTest."""

    def test_main_py_all_16_sections_render_without_error(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file("main.py", default_timeout=45)
        at.run()
        self.assertFalse(at.exception, msg=f"Initial main.py load error: {at.exception}")

        sections = list(at.sidebar.radio[0].options)
        self.assertEqual(len(sections), 16)

        for section in sections:
            at.sidebar.radio[0].set_value(section).run()
            self.assertFalse(
                at.exception,
                msg=f"AppTest exception on {section!r}: {at.exception}",
            )


class TestSecurityAndArtifactIntegrity(unittest.TestCase):
    """Verify security boundaries, secret hygiene, notebooks, and model files."""

    def test_no_committed_env_or_hardcoded_secrets(self) -> None:
        self.assertFalse((PROJECT_ROOT / ".env").exists())
        for py_file in PROJECT_ROOT.rglob("*.py"):
            if "__pycache__" in py_file.parts or "tests" in py_file.parts:
                continue
            txt = py_file.read_text(encoding="utf-8", errors="replace")
            self.assertIsNone(
                re.search(r"hf_[A-Za-z0-9]{15,}", txt),
                msg=f"Potential HF token literal found in {py_file}",
            )

    def test_upload_size_limit_and_sql_injection_blocked(self) -> None:
        with self.assertRaises(ValueError):
            parse_uploaded_csv(b"x" * (2 * 1024 * 1024), max_mb=1)

        with self.assertRaises(ReadOnlySQLValidationError):
            execute_readonly_sql("SELECT * FROM student_records; DELETE FROM student_records;", db_path=DEFAULT_SQLITE_DB_PATH)

        blocked = execute_agent_tool("delete_dataset_version", {"version_id": 1}, approved=False)
        self.assertEqual(blocked["status"], "PENDING_APPROVAL")

    def test_all_notebooks_and_9_models_valid(self) -> None:
        notebooks = [
            "notebooks/01_dataset_inspection.ipynb",
            "notebooks/02_exploratory_data_analysis.ipynb",
            "notebooks/03_machine_learning.ipynb",
            "mini_search_engine/notebooks/01_preprocessing_and_indexing.ipynb",
            "mini_search_engine/notebooks/02_tfidf_and_search.ipynb",
        ]
        for nb in notebooks:
            data = json.loads((PROJECT_ROOT / nb).read_text(encoding="utf-8"))
            self.assertGreater(len(data["cells"]), 0)

        expected_models = [
            "logistic_regression_pipeline.joblib",
            "decision_tree_pipeline.joblib",
            "random_forest_pipeline.joblib",
            "extended_clf_logistic_regression.joblib",
            "extended_clf_decision_tree.joblib",
            "extended_clf_random_forest.joblib",
            "salary_linear_regression_pipeline.joblib",
            "salary_decision_tree_regressor_pipeline.joblib",
            "salary_random_forest_regressor_pipeline.joblib",
        ]
        for m in expected_models:
            self.assertTrue((PROJECT_ROOT / "models" / m).exists(), msg=f"Missing model {m}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
