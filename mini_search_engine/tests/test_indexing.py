"""
Unit tests for Project 2 custom Hash-Map Inverted Index (mini_search_engine/src/indexing.py).
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from mini_search_engine.src.data_collection import RAW_DOCUMENTS_PATH, load_raw_documents  # noqa: E402
from mini_search_engine.src.indexing import (  # noqa: E402
    INDEX_REPORT_PATH,
    INVERTED_INDEX_PATH,
    InvertedIndex,
)


SAMPLE_PROCESSED_DOCS = [
    {
        "doc_id": "DOC_001",
        "title": "Artificial Intelligence Intro",
        "tokens": ["artificial", "intelligence", "search", "artificial", "intelligence"],
    },
    {
        "doc_id": "DOC_002",
        "title": "Search Algorithms",
        "tokens": ["search", "algorithm", "hash", "search"],
    },
    {
        "doc_id": "DOC_003",
        "title": "Intelligence Systems",
        "tokens": ["intelligence", "system", "model"],
    },
]


class TestCustomInvertedIndex(unittest.TestCase):
    """Test custom Hash-Map inverted index construction, positions, DF, and I/O."""

    def test_index_positions_tf_df_and_doc_lengths(self) -> None:
        idx = InvertedIndex()
        idx.build_from_documents(SAMPLE_PROCESSED_DOCS)

        validation = idx.validate()
        self.assertTrue(validation["passed"], msg=validation["errors"])

        # Duplicate token positions in same document without duplicate doc_id keys
        self.assertEqual(idx.lookup("artificial"), {"DOC_001": [0, 3]})
        self.assertEqual(idx.lookup("intelligence"), {"DOC_001": [1, 4], "DOC_003": [0]})
        self.assertEqual(idx.lookup("search"), {"DOC_001": [2], "DOC_002": [0, 3]})

        self.assertEqual(idx.get_term_frequency("artificial", "DOC_001"), 2)
        self.assertEqual(idx.get_term_frequency("search", "DOC_002"), 2)
        self.assertEqual(idx.get_term_frequency("missing_term", "DOC_001"), 0)

        self.assertEqual(idx.get_document_frequency("intelligence"), 2)
        self.assertEqual(idx.get_document_frequency("search"), 2)
        self.assertEqual(idx.get_document_frequency("algorithm"), 1)
        self.assertEqual(idx.get_document_frequency("nonexistent"), 0)

        self.assertEqual(idx.doc_lengths, {"DOC_001": 5, "DOC_002": 4, "DOC_003": 3})

    def test_rejects_duplicate_doc_id_and_empty_tokens(self) -> None:
        idx = InvertedIndex()
        idx.add_document("DOC_001", ["alpha", "beta"])
        with self.assertRaises(ValueError):
            idx.add_document("DOC_001", ["gamma"])
        with self.assertRaises(ValueError):
            idx.add_document("DOC_002", [])

    def test_serialization_and_reload_round_trip(self) -> None:
        idx = InvertedIndex()
        idx.build_from_documents(SAMPLE_PROCESSED_DOCS)

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "inverted_index.json"
            size_bytes = idx.save(out_path)
            self.assertGreater(size_bytes, 0)

            reloaded = InvertedIndex.load(out_path)
            self.assertEqual(reloaded.index, idx.index)
            self.assertEqual(reloaded.doc_freq, idx.doc_freq)
            self.assertEqual(reloaded.doc_lengths, idx.doc_lengths)
            self.assertEqual(reloaded.doc_metadata, idx.doc_metadata)


class TestPersistedCorpusIndexIntegrity(unittest.TestCase):
    """Verify the saved inverted index built from the 107-document corpus."""

    def test_persisted_index_matches_107_documents(self) -> None:
        self.assertTrue(INVERTED_INDEX_PATH.exists())
        self.assertTrue(INDEX_REPORT_PATH.exists())

        raw_docs = load_raw_documents(RAW_DOCUMENTS_PATH)["documents"]
        raw_ids = {d["doc_id"] for d in raw_docs}

        idx = InvertedIndex.load(INVERTED_INDEX_PATH)
        validation = idx.validate()
        self.assertTrue(validation["passed"], msg=validation["errors"])

        self.assertEqual(len(idx.doc_lengths), 107)
        self.assertEqual(set(idx.doc_metadata.keys()), raw_ids)
        self.assertGreater(len(idx.index), 10000)

        # Spot-check postings reference valid docs and DF equals posting-list size
        for term, postings in idx.index.items():
            self.assertEqual(idx.doc_freq[term], len(postings))
            self.assertTrue(set(postings.keys()).issubset(raw_ids))


if __name__ == "__main__":
    unittest.main(verbosity=2)
