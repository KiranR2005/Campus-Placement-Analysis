"""
Custom Hash-Map Inverted Index for Project 2: Mini Search Engine.

Implements an inverted index directly using Python dictionaries (Hash Maps):
    index[term][doc_id] = [pos_0, pos_1, ...]
where each posting stores the sorted 0-based token positions in that document
(so term frequency TF = len(positions), and document frequency DF = len(index[term])).
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from mini_search_engine.src.preprocessing import (
    PROCESSED_DOCUMENTS_PATH,
    load_processed_documents,
)


PROJECT2_ROOT = Path(__file__).resolve().parents[1]
INVERTED_INDEX_PATH = PROJECT2_ROOT / "data" / "processed" / "inverted_index.json"
INDEX_REPORT_PATH = PROJECT2_ROOT / "reports" / "index_report.md"


class InvertedIndex:
    """
    Custom Inverted Index backed by Python dictionaries (Hash Maps).

    Attributes:
        index: dict[str, dict[str, list[int]]] mapping term -> {doc_id: [positions]}.
        doc_lengths: dict[str, int] mapping doc_id -> total processed token count.
        doc_metadata: dict[str, dict[str, Any]] preserving document metadata.
        doc_freq: dict[str, int] mapping term -> number of distinct documents (DF).
        construction_time_sec: float elapsed time for building the index.
    """

    def __init__(self) -> None:
        self.index: dict[str, dict[str, list[int]]] = {}
        self.doc_lengths: dict[str, int] = {}
        self.doc_metadata: dict[str, dict[str, Any]] = {}
        self.doc_freq: dict[str, int] = {}
        self.construction_time_sec: float = 0.0

    def add_document(
        self,
        doc_id: str,
        tokens: list[str],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """
        Index a single preprocessed document into the Hash-Map inverted index.

        Prevents duplicate document entries and tracks document length, token
        positions, and document frequency.
        """
        doc_id_clean = str(doc_id).strip()
        if not doc_id_clean:
            raise ValueError("doc_id must be a non-empty string.")
        if doc_id_clean in self.doc_lengths:
            raise ValueError(f"Duplicate document entry rejected: {doc_id_clean!r}")
        if not tokens:
            raise ValueError(f"Cannot index empty token list for document {doc_id_clean!r}")

        self.doc_lengths[doc_id_clean] = len(tokens)
        self.doc_metadata[doc_id_clean] = dict(metadata) if metadata else {"doc_id": doc_id_clean}

        for position, term in enumerate(tokens):
            postings = self.index.get(term)
            if postings is None:
                # First occurrence of this term across the corpus
                self.index[term] = {doc_id_clean: [position]}
                self.doc_freq[term] = 1
            else:
                doc_positions = postings.get(doc_id_clean)
                if doc_positions is None:
                    postings[doc_id_clean] = [position]
                    self.doc_freq[term] = self.doc_freq.get(term, 0) + 1
                else:
                    doc_positions.append(position)

    def build_from_documents(self, documents: list[dict[str, Any]]) -> float:
        """Build the inverted index across a list of preprocessed document records."""
        self.index.clear()
        self.doc_lengths.clear()
        self.doc_metadata.clear()
        self.doc_freq.clear()

        start = time.perf_counter()
        for doc in documents:
            doc_id = doc["doc_id"]
            tokens = doc["tokens"]
            metadata = {
                "doc_id": doc_id,
                "title": doc.get("title", ""),
                "topic_category": doc.get("topic_category", ""),
                "source": doc.get("source", ""),
                "source_url": doc.get("source_url", ""),
                "raw_word_count": doc.get("raw_word_count", 0),
                "processed_token_count": len(tokens),
            }
            self.add_document(doc_id, tokens, metadata=metadata)
        self.construction_time_sec = time.perf_counter() - start
        return self.construction_time_sec

    def lookup(self, term: str) -> dict[str, list[int]]:
        """Return postings {doc_id: [positions]} for a term in O(1) average time."""
        return self.index.get(term, {})

    def get_term_frequency(self, term: str, doc_id: str) -> int:
        """Return term frequency TF(term, doc_id) in O(1) average time."""
        postings = self.index.get(term)
        if postings is None:
            return 0
        positions = postings.get(doc_id)
        return len(positions) if positions is not None else 0

    def get_document_frequency(self, term: str) -> int:
        """Return document frequency DF(term) in O(1) average time."""
        return self.doc_freq.get(term, 0)

    def validate(self) -> dict[str, Any]:
        """Verify structural invariants of postings, document IDs, and frequencies."""
        errors: list[str] = []
        valid_doc_ids = set(self.doc_metadata.keys())

        if set(self.doc_lengths.keys()) != valid_doc_ids:
            errors.append("Mismatch between doc_lengths keys and doc_metadata keys.")

        counted_positions = 0
        for term, postings in self.index.items():
            if not postings:
                errors.append(f"Term {term!r} has an empty posting dictionary.")
                continue

            if self.doc_freq.get(term) != len(postings):
                errors.append(
                    f"DF mismatch for {term!r}: doc_freq={self.doc_freq.get(term)}, "
                    f"posting_len={len(postings)}."
                )

            for doc_id, positions in postings.items():
                if doc_id not in valid_doc_ids:
                    errors.append(f"Posting for {term!r} references unknown doc_id {doc_id!r}.")
                if not positions:
                    errors.append(f"Empty position list for term {term!r}, doc {doc_id!r}.")
                counted_positions += len(positions)

        expected_positions = sum(self.doc_lengths.values())
        if counted_positions != expected_positions:
            errors.append(
                f"Total indexed positions ({counted_positions}) != sum of doc_lengths ({expected_positions})."
            )

        return {
            "passed": len(errors) == 0,
            "errors": errors,
            "verified_documents": len(valid_doc_ids),
            "verified_terms": len(self.index),
            "verified_positions": counted_positions,
        }

    def compute_statistics(self, top_n: int = 20) -> dict[str, Any]:
        """Calculate corpus, vocabulary, posting-list, and timing statistics."""
        num_docs = len(self.doc_lengths)
        num_terms = len(self.index)
        lengths = list(self.doc_lengths.values())
        total_occurrences = sum(lengths)

        posting_lengths = [len(postings) for postings in self.index.values()]
        term_totals = Counter(
            {
                term: sum(len(pos) for pos in postings.values())
                for term, postings in self.index.items()
            }
        )
        top_terms = [
            {
                "term": term,
                "total_frequency": freq,
                "document_frequency": self.doc_freq[term],
            }
            for term, freq in term_totals.most_common(top_n)
        ]

        return {
            "total_documents_indexed": num_docs,
            "total_unique_terms": num_terms,
            "total_token_occurrences": total_occurrences,
            "average_document_length": round(total_occurrences / num_docs, 2) if num_docs else 0.0,
            "maximum_document_length": max(lengths) if lengths else 0,
            "minimum_document_length": min(lengths) if lengths else 0,
            "average_posting_list_length": (
                round(sum(posting_lengths) / num_terms, 2) if num_terms else 0.0
            ),
            "max_posting_list_length": max(posting_lengths) if posting_lengths else 0,
            "construction_time_sec": round(self.construction_time_sec, 6),
            "most_frequent_terms": top_terms,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete index structure to a JSON-compatible dictionary."""
        return {
            "metadata": {
                "total_documents": len(self.doc_lengths),
                "total_unique_terms": len(self.index),
                "construction_time_sec": self.construction_time_sec,
            },
            "doc_lengths": self.doc_lengths,
            "doc_metadata": self.doc_metadata,
            "doc_freq": self.doc_freq,
            "index": self.index,
        }

    def save(self, output_path: Path = INVERTED_INDEX_PATH) -> int:
        """Persist the inverted index to JSON and return file size in bytes."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(self.to_dict(), ensure_ascii=False)
        output_path.write_text(serialized, encoding="utf-8")
        return output_path.stat().st_size

    @classmethod
    def load(cls, input_path: Path = INVERTED_INDEX_PATH) -> "InvertedIndex":
        """Reload a serialized InvertedIndex from JSON."""
        if not input_path.exists():
            raise FileNotFoundError(f"Inverted index file not found: {input_path}")
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        instance = cls()
        instance.doc_lengths = {str(k): int(v) for k, v in payload["doc_lengths"].items()}
        instance.doc_metadata = dict(payload["doc_metadata"])
        instance.doc_freq = {str(k): int(v) for k, v in payload["doc_freq"].items()}
        instance.index = {
            str(term): {str(doc_id): list(pos) for doc_id, pos in postings.items()}
            for term, postings in payload["index"].items()
        }
        instance.construction_time_sec = float(
            payload.get("metadata", {}).get("construction_time_sec", 0.0)
        )
        return instance


def generate_index_report(
    stats: dict[str, Any],
    storage_size_bytes: int,
    validation: dict[str, Any],
    report_path: Path = INDEX_REPORT_PATH,
) -> Path:
    """Write mini_search_engine/reports/index_report.md from measured index stats."""
    storage_kb = storage_size_bytes / 1024.0
    storage_mb = storage_size_bytes / (1024.0 * 1024.0)

    lines = [
        "# Mini Search Engine — Inverted Index Report",
        "",
        "**Index File:** `mini_search_engine/data/processed/inverted_index.json`  ",
        "**Source Corpus:** `mini_search_engine/data/processed/processed_documents.json`  ",
        f"**Validation Status:** **{'PASSED' if validation['passed'] else 'FAILED'}**",
        "",
        "---",
        "",
        "## 1. Index Statistics",
        "",
        "| Metric | Measured Value |",
        "|---|---:|",
        f"| Total Documents Indexed | {stats['total_documents_indexed']} |",
        f"| Total Unique Terms (Vocabulary Size) | {stats['total_unique_terms']:,} |",
        f"| Total Token Occurrences | {stats['total_token_occurrences']:,} |",
        f"| Average Document Length (tokens) | {stats['average_document_length']:,.2f} |",
        f"| Maximum Document Length (tokens) | {stats['maximum_document_length']:,} |",
        f"| Minimum Document Length (tokens) | {stats['minimum_document_length']:,} |",
        f"| Average Posting-List Length (docs/term) | {stats['average_posting_list_length']:.2f} |",
        f"| Maximum Posting-List Length (docs/term) | {stats['max_posting_list_length']} |",
        f"| Index Construction Time | {stats['construction_time_sec']:.6f} s |",
        f"| Index Storage Size | {storage_size_bytes:,} bytes ({storage_kb:,.2f} KB / {storage_mb:.2f} MB) |",
        "",
        "---",
        "",
        "## 2. Top 20 Most Frequent Terms",
        "",
        "| Rank | Term | Total Corpus Frequency | Document Frequency (DF) |",
        "|---:|---|---:|---:|",
    ]

    for rank, item in enumerate(stats["most_frequent_terms"], start=1):
        lines.append(
            f"| {rank} | `{item['term']}` | {item['total_frequency']:,} | {item['document_frequency']} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Structural Validation Summary",
            "",
            f"- Verified Documents: `{validation['verified_documents']}`",
            f"- Verified Vocabulary Terms: `{validation['verified_terms']:,}`",
            f"- Verified Indexed Positions: `{validation['verified_positions']:,}`",
            f"- Validation Errors: `{len(validation['errors'])}`",
        ]
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def build_and_save_index(
    processed_path: Path = PROCESSED_DOCUMENTS_PATH,
    index_output_path: Path = INVERTED_INDEX_PATH,
    report_path: Path = INDEX_REPORT_PATH,
) -> tuple[InvertedIndex, dict[str, Any], int, dict[str, Any]]:
    """Build, validate, save, and report on the custom inverted index."""
    payload = load_processed_documents(processed_path)
    idx = InvertedIndex()
    idx.build_from_documents(payload["documents"])

    validation = idx.validate()
    if not validation["passed"]:
        raise ValueError(f"Index validation failed: {validation['errors']}")

    storage_size_bytes = idx.save(index_output_path)
    stats = idx.compute_statistics(top_n=20)
    generate_index_report(
        stats=stats,
        storage_size_bytes=storage_size_bytes,
        validation=validation,
        report_path=report_path,
    )
    return idx, stats, storage_size_bytes, validation


def main() -> None:
    """CLI entry point to construct and save the inverted index."""
    _, stats, size_bytes, validation = build_and_save_index()
    print("=" * 72)
    print("MINI SEARCH ENGINE — INVERTED INDEX CONSTRUCTION COMPLETE")
    print("=" * 72)
    print(f"Documents indexed: {stats['total_documents_indexed']}")
    print(f"Unique terms: {stats['total_unique_terms']:,}")
    print(f"Total token occurrences: {stats['total_token_occurrences']:,}")
    print(f"Avg / Min / Max doc length: {stats['average_document_length']} / {stats['minimum_document_length']} / {stats['maximum_document_length']}")
    print(f"Avg posting-list length: {stats['average_posting_list_length']}")
    print(f"Construction time: {stats['construction_time_sec']:.6f} s")
    print(f"Storage size: {size_bytes:,} bytes ({size_bytes / (1024 * 1024):.2f} MB)")
    print(f"Validation passed: {validation['passed']}")


if __name__ == "__main__":
    main()
