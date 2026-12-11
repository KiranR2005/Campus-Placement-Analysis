"""
Dataset validation and collection unit tests for Project 2: Mini Search Engine.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from mini_search_engine.src.data_collection import (  # noqa: E402
    DATASET_REPORT_PATH,
    RAW_DOCUMENTS_PATH,
    compute_content_sha256,
    load_raw_documents,
    validate_corpus_dataset,
)


def _make_sample_doc(idx: int, content_suffix: str | None = None) -> dict:
    body = f"Sample technical Wikipedia content for document {idx}. " + ("word " * 110)
    if content_suffix:
        body = f"{body} {content_suffix}"
    return {
        "doc_id": f"DOC_{idx:04d}",
        "wikipedia_page_id": 1000 + idx,
        "title": f"Sample Topic {idx}",
        "topic_category": "Computer Science & Theory",
        "source": "Wikipedia (en.wikipedia.org)",
        "source_url": f"https://en.wikipedia.org/wiki/Sample_Topic_{idx}",
        "license": "CC BY-SA 4.0",
        "attribution": "Wikipedia contributors",
        "content": body,
        "word_count": len(body.split()),
        "content_sha256": compute_content_sha256(body),
    }


class TestCorpusValidationLogic(unittest.TestCase):
    """Test validation rules for size, uniqueness, URLs, titles, and content."""

    def test_rejects_fewer_than_100_documents(self) -> None:
        docs = [_make_sample_doc(i) for i in range(1, 51)]
        summary = validate_corpus_dataset({"documents": docs}, min_documents=100)
        self.assertFalse(summary["passed"])
        self.assertEqual(summary["total_documents"], 50)

    def test_detects_duplicate_ids_urls_and_content(self) -> None:
        docs = [_make_sample_doc(i) for i in range(1, 101)]
        # Introduce duplicate doc_id, duplicate URL, and duplicate content
        dup_doc = _make_sample_doc(101)
        dup_doc["doc_id"] = docs[0]["doc_id"]
        dup_doc["source_url"] = docs[1]["source_url"]
        dup_doc["content"] = docs[2]["content"]
        docs.append(dup_doc)

        summary = validate_corpus_dataset({"documents": docs}, min_documents=100)
        self.assertFalse(summary["passed"])
        self.assertEqual(summary["duplicate_ids"], 1)
        self.assertEqual(summary["duplicate_urls"], 1)
        self.assertEqual(summary["duplicate_contents"], 1)

    def test_detects_empty_title_content_and_invalid_url(self) -> None:
        docs = [_make_sample_doc(i) for i in range(1, 102)]
        docs[0]["title"] = "   "
        docs[1]["content"] = ""
        docs[2]["source_url"] = "not-a-valid-url"

        summary = validate_corpus_dataset({"documents": docs}, min_documents=100)
        self.assertFalse(summary["passed"])
        self.assertEqual(summary["empty_titles"], 1)
        self.assertEqual(summary["empty_contents"], 1)
        self.assertEqual(summary["invalid_urls"], 1)


class TestCollectedWikipediaCorpus(unittest.TestCase):
    """Verify the actual collected Wikipedia corpus in data/raw/documents.json."""

    def test_collected_corpus_meets_all_requirements(self) -> None:
        self.assertTrue(
            RAW_DOCUMENTS_PATH.exists(),
            msg=f"Missing collected corpus at {RAW_DOCUMENTS_PATH}",
        )
        self.assertTrue(
            DATASET_REPORT_PATH.exists(),
            msg=f"Missing dataset report at {DATASET_REPORT_PATH}",
        )

        dataset = load_raw_documents(RAW_DOCUMENTS_PATH)
        summary = validate_corpus_dataset(dataset, min_documents=100)

        self.assertTrue(summary["passed"], msg=f"Validation errors: {summary['errors']}")
        self.assertGreaterEqual(summary["total_documents"], 100)
        self.assertEqual(summary["unique_document_count"], summary["total_documents"])
        self.assertEqual(summary["unique_id_count"], summary["total_documents"])
        self.assertEqual(summary["unique_url_count"], summary["total_documents"])
        self.assertEqual(summary["duplicate_ids"], 0)
        self.assertEqual(summary["duplicate_urls"], 0)
        self.assertEqual(summary["duplicate_contents"], 0)
        self.assertEqual(summary["empty_titles"], 0)
        self.assertEqual(summary["empty_contents"], 0)
        self.assertEqual(summary["invalid_urls"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
