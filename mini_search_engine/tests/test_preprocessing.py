"""
Unit tests for Project 2 text preprocessing (mini_search_engine/src/preprocessing.py).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from mini_search_engine.src.data_collection import RAW_DOCUMENTS_PATH, load_raw_documents  # noqa: E402
from mini_search_engine.src.preprocessing import (  # noqa: E402
    PROCESSED_DOCUMENTS_PATH,
    PreprocessorConfig,
    load_processed_documents,
    normalize_text,
    preprocess_document,
    preprocess_text,
    remove_stopwords,
    tokenize,
)


class TestTextPreprocessing(unittest.TestCase):
    """Test normalization, tokenization, stop-word removal, and edge cases."""

    def test_lowercase_and_punctuation_removal(self) -> None:
        raw = "Artificial Intelligence (AI), Machine-Learning & Hash-Tables!"
        normalized = normalize_text(raw)
        self.assertEqual(normalized, "artificial intelligence ai machine learning hash tables")

        tokens = preprocess_text(raw)
        self.assertIn("artificial", tokens)
        self.assertIn("intelligence", tokens)
        self.assertIn("ai", tokens)
        self.assertIn("machine", tokens)
        self.assertIn("learning", tokens)
        self.assertTrue(all(tok.islower() and tok.isalpha() for tok in tokens))

    def test_stopword_removal_and_tokenization(self) -> None:
        tokens = tokenize("the quick brown fox is in a hash table and binary search")
        filtered = remove_stopwords(tokens)
        for sw in ("the", "is", "in", "and"):
            self.assertNotIn(sw, filtered)
        for content_word in ("quick", "brown", "fox", "hash", "table", "binary", "search"):
            self.assertIn(content_word, filtered)

    def test_empty_and_invalid_inputs_handled_safely(self) -> None:
        for bad_input in ("", "   ", "12345 !!! ---", None, 42, ["list"]):
            self.assertEqual(preprocess_text(bad_input), [])

        self.assertIsNone(preprocess_document({"doc_id": "DOC_X", "title": "Empty", "content": ""}))
        self.assertIsNone(preprocess_document({"doc_id": "", "title": "No ID", "content": "valid text"}))

    def test_query_and_document_consistency(self) -> None:
        doc_tokens = preprocess_text("Inverted Index & TF-IDF Ranking!")
        query_tokens = preprocess_text("  inverted   index tf-idf ranking ")
        self.assertEqual(doc_tokens, query_tokens)

    def test_optional_stemming(self) -> None:
        no_stem = preprocess_text("algorithms computing", PreprocessorConfig(use_stemming=False))
        with_stem = preprocess_text("algorithms computing", PreprocessorConfig(use_stemming=True))
        self.assertEqual(no_stem, ["algorithms", "computing"])
        self.assertEqual(with_stem, ["algorithm", "comput"])

    def test_document_id_and_title_preserved(self) -> None:
        raw_doc = {
            "doc_id": "DOC_0001",
            "title": "Algorithm",
            "topic_category": "Algorithms & Data Structures",
            "source": "Wikipedia (en.wikipedia.org)",
            "source_url": "https://en.wikipedia.org/wiki/Algorithm",
            "content": "An algorithm is a finite sequence of rigorous instructions.",
        }
        processed = preprocess_document(raw_doc)
        self.assertIsNotNone(processed)
        self.assertEqual(processed["doc_id"], "DOC_0001")
        self.assertEqual(processed["title"], "Algorithm")
        self.assertIn("algorithm", processed["tokens"])
        self.assertIn("instructions", processed["tokens"])


class TestProcessedCorpusIntegrity(unittest.TestCase):
    """Verify the preprocessed 107-document corpus on disk."""

    def test_processed_corpus_matches_all_107_raw_documents(self) -> None:
        raw_docs = load_raw_documents(RAW_DOCUMENTS_PATH)["documents"]
        processed_payload = load_processed_documents(PROCESSED_DOCUMENTS_PATH)
        processed_docs = processed_payload["documents"]

        self.assertEqual(len(raw_docs), 107)
        self.assertEqual(len(processed_docs), 107)

        raw_ids = [d["doc_id"] for d in raw_docs]
        proc_ids = [d["doc_id"] for d in processed_docs]
        self.assertEqual(raw_ids, proc_ids)
        self.assertEqual(len(set(proc_ids)), 107)

        for d in processed_docs:
            self.assertGreater(len(d["tokens"]), 0)
            self.assertEqual(d["processed_token_count"], len(d["tokens"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
