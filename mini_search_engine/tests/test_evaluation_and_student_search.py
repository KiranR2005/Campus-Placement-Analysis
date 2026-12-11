"""
Tests for Phase 9: Search evaluation benchmarks, reports, Student-Profile Search,
and Mini Search Engine Streamlit UI.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import pandas as pd  # noqa: E402

from mini_search_engine.src.evaluation import (  # noqa: E402
    ALGORITHM_ANALYSIS_PATH,
    PERFORMANCE_REPORT_PATH,
    evaluate_student_search,
    evaluate_wikipedia_search,
)
from mini_search_engine.src.student_search import StudentProfileSearchEngine  # noqa: E402
from src.data_management.dataset_generator import SYNTHETIC_CSV_PATH  # noqa: E402


class TestSearchEvaluationAndStudentSearch(unittest.TestCase):
    """Verify Wikipedia search benchmarks, student-profile index, and UI import."""

    def test_wikipedia_search_benchmarks_and_reports(self) -> None:
        self.assertTrue(PERFORMANCE_REPORT_PATH.exists())
        self.assertTrue(ALGORITHM_ANALYSIS_PATH.exists())

        res = evaluate_wikipedia_search()
        self.assertEqual(res["corpus_size"], 107)
        self.assertGreaterEqual(res["mean_reciprocal_rank"], 0.8)
        self.assertEqual(len(res["query_benchmarks"]), 8)

    def test_student_profile_search_tfidf_and_keyword(self) -> None:
        df = pd.read_csv(SYNTHETIC_CSV_PATH).head(250)
        eng = StudentProfileSearchEngine(df)
        self.assertEqual(len(eng.index.doc_lengths), 250)

        res_tfidf = eng.search_tfidf("python machine learning", top_k=5, branch="CSE")
        res_kw = eng.search_keyword_match("python machine learning", top_k=5, branch="CSE")
        self.assertGreaterEqual(res_tfidf["execution_time_ms"], 0.0)
        self.assertGreaterEqual(res_kw["execution_time_ms"], 0.0)
        for r in res_tfidf["results"]:
            self.assertEqual(r["branch"], "CSE")

        bench = evaluate_student_search(eng)
        self.assertEqual(bench["student_profiles_indexed"], 250)

    def test_search_streamlit_ui_apptest(self) -> None:
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file("mini_search_engine/dashboard/app.py", default_timeout=25)
        at.run()
        self.assertFalse(at.exception, msg=f"Mini Search Engine AppTest error: {at.exception}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
