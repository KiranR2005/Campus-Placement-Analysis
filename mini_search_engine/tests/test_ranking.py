"""
Unit tests for Project 2 custom TF-IDF ranking (mini_search_engine/src/ranking.py).
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from mini_search_engine.src.indexing import INVERTED_INDEX_PATH, InvertedIndex  # noqa: E402
from mini_search_engine.src.ranking import (  # noqa: E402
    TFIDFRanker,
    compute_idf,
    compute_tf,
    compute_tfidf,
    cosine_similarity,
    vector_l2_norm,
)


def _build_fixture_index() -> InvertedIndex:
    idx = InvertedIndex()
    idx.build_from_documents(
        [
            {
                "doc_id": "DOC_A",
                "title": "AI Overview",
                "tokens": ["artificial", "intelligence", "artificial", "search"],
            },
            {
                "doc_id": "DOC_B",
                "title": "Search Systems",
                "tokens": ["search", "index", "hash", "table"],
            },
            {
                "doc_id": "DOC_C",
                "title": "Database Index",
                "tokens": ["database", "index", "sql", "query"],
            },
        ]
    )
    return idx


class TestCustomTFIDFAndCosine(unittest.TestCase):
    """Test TF, IDF, TF-IDF, L2 normalization, and cosine similarity."""

    def test_tf_idf_and_tfidf_formulas(self) -> None:
        self.assertAlmostEqual(compute_tf(2, 4), 0.5)
        self.assertEqual(compute_tf(0, 4), 0.0)
        self.assertEqual(compute_tf(2, 0), 0.0)

        expected_idf = math.log((3 + 1) / (2 + 1)) + 1.0
        self.assertAlmostEqual(compute_idf(3, 2), expected_idf)
        self.assertEqual(compute_idf(0, 0), 0.0)

        self.assertAlmostEqual(compute_tfidf(0.5, expected_idf), 0.5 * expected_idf)
        self.assertEqual(compute_tfidf(0.0, expected_idf), 0.0)

    def test_cosine_similarity_and_zero_division_safety(self) -> None:
        v1 = {"a": 1.0, "b": 2.0}
        v2 = {"a": 2.0, "b": 4.0}
        v3 = {"c": 3.0}

        self.assertAlmostEqual(cosine_similarity(v1, v2), 1.0, places=6)
        self.assertEqual(cosine_similarity(v1, v3), 0.0)
        self.assertEqual(cosine_similarity({}, v1), 0.0)
        self.assertEqual(cosine_similarity({"a": 0.0}, v1), 0.0)
        self.assertAlmostEqual(vector_l2_norm({"a": 3.0, "b": 4.0}), 5.0)

    def test_ranker_handles_unknown_and_empty_queries(self) -> None:
        idx = _build_fixture_index()
        ranker = TFIDFRanker(idx)

        q_empty, known_e, unk_e = ranker.compute_query_vector([])
        self.assertEqual(q_empty, {})
        self.assertEqual(known_e, [])
        self.assertEqual(unk_e, [])

        q_unk, known_u, unk_u = ranker.compute_query_vector(["nonexistent_xyz"])
        self.assertEqual(q_unk, {})
        self.assertEqual(known_u, [])
        self.assertEqual(unk_u, ["nonexistent_xyz"])

        q_mixed, known_m, unk_m = ranker.compute_query_vector(["artificial", "unknown_xyz"])
        self.assertEqual(known_m, ["artificial"])
        self.assertEqual(unk_m, ["unknown_xyz"])
        self.assertIn("artificial", q_mixed)

    def test_ranker_matches_explicit_sparse_cosine_similarity(self) -> None:
        idx = _build_fixture_index()
        ranker = TFIDFRanker(idx)

        q_vec, known, _ = ranker.compute_query_vector(["artificial", "intelligence"])
        postings = {t: idx.lookup(t) for t in known}
        scored = ranker.score_candidates(q_vec, postings)

        doc_a_vec = ranker.get_document_tfidf_vector("DOC_A")
        expected_cos = cosine_similarity(q_vec, doc_a_vec)
        self.assertAlmostEqual(scored["DOC_A"]["cosine_similarity"], expected_cos, places=6)

    def test_persisted_107_doc_norms_are_finite_and_positive(self) -> None:
        idx = InvertedIndex.load(INVERTED_INDEX_PATH)
        ranker = TFIDFRanker(idx)
        self.assertEqual(ranker.num_docs, 107)
        for doc_id, norm in ranker.doc_norms.items():
            self.assertTrue(math.isfinite(norm) and norm > 0.0, msg=f"Bad norm for {doc_id}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
