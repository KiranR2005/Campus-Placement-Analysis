"""
Unit and integration tests for Project 2 ranked search & snippets (mini_search_engine/src/search.py).
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from mini_search_engine.src.indexing import InvertedIndex  # noqa: E402
from mini_search_engine.src.search import MiniSearchEngine, generate_snippet  # noqa: E402


class TestSearchEngineLogic(unittest.TestCase):
    """Test query processing, ranking order, tie-breaking, and snippet edge cases."""

    @classmethod
    def setUpClass(cls) -> None:
        idx = InvertedIndex()
        docs = [
            {
                "doc_id": "DOC_002",
                "title": "Second Identical Doc",
                "topic_category": "Testing",
                "source": "Test",
                "source_url": "https://example.org/doc2",
                "tokens": ["python", "search", "ranking"],
            },
            {
                "doc_id": "DOC_001",
                "title": "First Identical Doc",
                "topic_category": "Testing",
                "source": "Test",
                "source_url": "https://example.org/doc1",
                "tokens": ["python", "search", "ranking"],
            },
            {
                "doc_id": "DOC_003",
                "title": "Python Heavy Doc",
                "topic_category": "Testing",
                "source": "Test",
                "source_url": "https://example.org/doc3",
                "tokens": ["python", "python", "python", "algorithm", "hash"],
            },
        ]
        idx.build_from_documents(docs)
        raw_docs = {
            "DOC_001": {"doc_id": "DOC_001", "title": "First Identical Doc", "content": "Python search ranking example text."},
            "DOC_002": {"doc_id": "DOC_002", "title": "Second Identical Doc", "content": "Python search ranking example text."},
            "DOC_003": {"doc_id": "DOC_003", "title": "Python Heavy Doc", "content": "Python python python algorithm hash example."},
        }
        cls.engine = MiniSearchEngine(index=idx, raw_documents=raw_docs)

    def test_empty_and_unknown_queries_do_not_crash(self) -> None:
        for q in ("", "   ", "the and of", "!!!???", "zzzz_unknown_token_123"):
            resp = self.engine.search(q, top_k=5)
            self.assertEqual(resp.results, [])
            self.assertEqual(resp.metrics["returned_document_count"], 0)

    def test_deterministic_tie_breaking_and_no_duplicates(self) -> None:
        resp = self.engine.search("python search ranking", top_k=10)
        ids = [r["doc_id"] for r in resp.results]
        self.assertEqual(len(ids), len(set(ids)))
        # DOC_001 and DOC_002 have identical vectors; DOC_001 must precede DOC_002
        self.assertEqual(ids[:2], ["DOC_001", "DOC_002"])

    def test_result_limit_respected(self) -> None:
        resp = self.engine.search("python", top_k=2)
        self.assertEqual(len(resp.results), 2)
        self.assertEqual(resp.metrics["returned_document_count"], 2)

    def test_snippet_handles_start_end_and_long_text(self) -> None:
        start_text = "Algorithm starts right at the beginning of this long document. " + ("padding " * 60)
        s_start = generate_snippet(start_text, ["algorithm"], window_chars=100)
        self.assertIn("**Algorithm**", s_start)
        self.assertFalse(s_start.startswith("... "))
        self.assertTrue(s_start.endswith(" ..."))
        self.assertLess(len(s_start), len(start_text))

        end_text = ("padding " * 60) + "and finally here is inverted index at the end."
        s_end = generate_snippet(end_text, ["inverted"], window_chars=100)
        self.assertIn("**inverted**", s_end)
        self.assertTrue(s_end.startswith("... "))
        self.assertFalse(s_end.endswith(" ..."))


class TestCorpusSearchIntegration(unittest.TestCase):
    """Verify end-to-end ranked search across all 107 persisted Wikipedia articles."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = MiniSearchEngine.from_disk()
        cls.valid_ids = set(cls.engine.index.doc_metadata.keys())

    def test_all_107_documents_indexed_and_searchable(self) -> None:
        self.assertEqual(len(self.valid_ids), 107)

        # Single-term & multi-term queries with punctuation/uppercase
        for query in (
            "Algorithm",
            "inverted index",
            "MACHINE LEARNING & GRADIENT DESCENT!",
            "Hash Table, Time Complexity?",
            "MySQL database ACID transaction",
        ):
            resp = self.engine.search(query, top_k=10)
            self.assertGreater(len(resp.results), 0, msg=f"No results for {query!r}")
            scores = [r["relevance_score"] for r in resp.results]
            # Descending, finite, non-negative scores
            self.assertTrue(all(math.isfinite(s) and 0.0 <= s <= 1.0 for s in scores))
            self.assertEqual(scores, sorted(scores, reverse=True))

            # Metadata, URL, snippet, and unique IDs preserved
            seen_ids: set[str] = set()
            for r in resp.results:
                self.assertIn(r["doc_id"], self.valid_ids)
                self.assertNotIn(r["doc_id"], seen_ids)
                seen_ids.add(r["doc_id"])
                self.assertTrue(r["title"])
                self.assertTrue(r["source_url"].startswith("https://"))
                self.assertTrue(r["snippet"])
                self.assertGreater(len(r["matching_terms"]), 0)

            # Performance metadata checks
            m = resp.metrics
            self.assertGreaterEqual(m["total_execution_time_ms"], 0.0)
            self.assertEqual(m["returned_document_count"], len(resp.results))
            self.assertGreaterEqual(m["candidate_document_count"], m["returned_document_count"])

    def test_expected_top_hits_on_real_corpus(self) -> None:
        self.assertEqual(self.engine.search("inverted index", top_k=1).results[0]["title"], "Inverted index")
        self.assertEqual(self.engine.search("gradient descent", top_k=1).results[0]["title"], "Gradient descent")
        self.assertEqual(self.engine.search("hash table", top_k=1).results[0]["title"], "Hash table")


if __name__ == "__main__":
    unittest.main(verbosity=2)
