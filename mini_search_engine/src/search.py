"""
Ranked search query processing and snippet extraction for Project 2: Mini Search Engine.

Combines:
1. Unified text preprocessing (preprocessing.py)
2. Hash-Map inverted index lookup (indexing.py)
3. Custom TF-IDF & cosine similarity ranking (ranking.py)
4. Contextual snippet generation from original raw document text
5. Detailed per-stage query-time performance instrumentation
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mini_search_engine.src.data_collection import RAW_DOCUMENTS_PATH, load_raw_documents
from mini_search_engine.src.indexing import INVERTED_INDEX_PATH, InvertedIndex
from mini_search_engine.src.preprocessing import PreprocessorConfig, DEFAULT_CONFIG, preprocess_text
from mini_search_engine.src.ranking import TFIDFRanker


@dataclass(frozen=True)
class SearchResponse:
    """Complete search output including ranked results and timing breakdown."""

    query: str
    processed_terms: list[str]
    known_terms: list[str]
    unknown_terms: list[str]
    results: list[dict[str, Any]]
    metrics: dict[str, Any]


def generate_snippet(
    raw_text: str,
    matching_terms: list[str],
    window_chars: int = 240,
    highlight_prefix: str = "**",
    highlight_suffix: str = "**",
) -> str:
    """
    Extract a readable contextual snippet around the earliest matching term
    in the original document text and mark matched terms cleanly.

    Handles matches near the beginning or end of the document without cutting
    words abruptly or returning the entire article.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        return ""

    clean_text = re.sub(r"\s+", " ", raw_text).strip()
    if len(clean_text) <= window_chars:
        snippet = clean_text
        if matching_terms:
            pattern = re.compile(
                r"\b(" + "|".join(re.escape(t) for t in sorted(set(matching_terms), key=len, reverse=True)) + r")\b",
                flags=re.IGNORECASE,
            )
            snippet = pattern.sub(rf"{highlight_prefix}\1{highlight_suffix}", snippet)
        return snippet

    match_pos = 0
    if matching_terms:
        pattern = re.compile(
            r"\b(" + "|".join(re.escape(t) for t in sorted(set(matching_terms), key=len, reverse=True)) + r")\b",
            flags=re.IGNORECASE,
        )
        m = pattern.search(clean_text)
        if m is not None:
            match_pos = m.start()
    else:
        pattern = None

    half_window = window_chars // 2
    start = max(0, match_pos - half_window)
    end = min(len(clean_text), start + window_chars)
    if end == len(clean_text):
        start = max(0, end - window_chars)

    # Snap boundaries to whitespace to avoid splitting words
    if start > 0:
        next_space = clean_text.find(" ", start)
        if next_space != -1 and next_space < match_pos:
            start = next_space + 1
    if end < len(clean_text):
        prev_space = clean_text.rfind(" ", start, end)
        if prev_space != -1 and prev_space > match_pos:
            end = prev_space

    snippet = clean_text[start:end].strip()
    if pattern is not None:
        snippet = pattern.sub(rf"{highlight_prefix}\1{highlight_suffix}", snippet)

    prefix = "... " if start > 0 else ""
    suffix = " ..." if end < len(clean_text) else ""
    return f"{prefix}{snippet}{suffix}"


class MiniSearchEngine:
    """
    End-to-end search engine powered by custom Hash-Map InvertedIndex and TF-IDF ranking.
    """

    def __init__(
        self,
        index: InvertedIndex,
        raw_documents: dict[str, dict[str, Any]] | None = None,
        config: PreprocessorConfig = DEFAULT_CONFIG,
    ) -> None:
        self.index = index
        self.ranker = TFIDFRanker(index)
        self.raw_documents = raw_documents or {}
        self.config = config

    @classmethod
    def from_disk(
        cls,
        index_path: Path = INVERTED_INDEX_PATH,
        raw_documents_path: Path = RAW_DOCUMENTS_PATH,
        config: PreprocessorConfig = DEFAULT_CONFIG,
    ) -> "MiniSearchEngine":
        """Load persisted inverted index and raw corpus text from disk."""
        index = InvertedIndex.load(index_path)
        raw_payload = load_raw_documents(raw_documents_path)
        raw_map = {
            str(doc["doc_id"]): doc
            for doc in raw_payload.get("documents", [])
            if doc.get("doc_id")
        }
        return cls(index=index, raw_documents=raw_map, config=config)

    def search(
        self,
        query: str,
        top_k: int = 10,
        snippet_chars: int = 240,
        filter_stopwords: bool | None = None,
    ) -> SearchResponse:
        """
        Execute a ranked TF-IDF cosine-similarity search across all indexed documents.
        """
        if top_k < 0:
            raise ValueError("top_k must be non-negative.")

        total_start = time.perf_counter()

        # 1. Query preprocessing
        t0 = time.perf_counter()
        cfg = (
            self.config
            if filter_stopwords is None
            else PreprocessorConfig(
                lowercase=self.config.lowercase,
                remove_punctuation=self.config.remove_punctuation,
                remove_stopwords=filter_stopwords,
                use_stemming=self.config.use_stemming,
                min_token_length=self.config.min_token_length,
            )
        )
        processed_terms = preprocess_text(query, config=cfg)
        preproc_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Candidate retrieval from inverted index
        t1 = time.perf_counter()
        query_vector, known_terms, unknown_terms = self.ranker.compute_query_vector(
            processed_terms
        )
        candidate_postings: dict[str, dict[str, list[int]]] = {}
        doc_matched_terms: dict[str, list[str]] = {}
        for term in known_terms:
            postings = self.index.lookup(term)
            candidate_postings[term] = postings
            for doc_id in postings:
                doc_matched_terms.setdefault(doc_id, []).append(term)
        retrieval_ms = (time.perf_counter() - t1) * 1000.0

        if not query_vector or not doc_matched_terms or top_k == 0:
            total_ms = (time.perf_counter() - total_start) * 1000.0
            return SearchResponse(
                query=query if isinstance(query, str) else "",
                processed_terms=processed_terms,
                known_terms=known_terms,
                unknown_terms=unknown_terms,
                results=[],
                metrics={
                    "preprocessing_time_ms": round(preproc_ms, 4),
                    "candidate_retrieval_time_ms": round(retrieval_ms, 4),
                    "tfidf_scoring_time_ms": 0.0,
                    "ranking_time_ms": 0.0,
                    "total_execution_time_ms": round(total_ms, 4),
                    "query_term_count": len(processed_terms),
                    "known_term_count": len(known_terms),
                    "candidate_document_count": len(doc_matched_terms),
                    "returned_document_count": 0,
                },
            )

        # 3. TF-IDF & cosine similarity scoring
        t2 = time.perf_counter()
        doc_scores = self.ranker.score_candidates(query_vector, candidate_postings)
        scoring_ms = (time.perf_counter() - t2) * 1000.0

        # 4. Deterministic ranking: (-score, -matched_term_count, doc_id)
        t3 = time.perf_counter()
        ranked_doc_ids = sorted(
            doc_scores.keys(),
            key=lambda doc_id: (
                -round(doc_scores[doc_id]["cosine_similarity"], 12),
                -len(doc_matched_terms[doc_id]),
                doc_id,
            ),
        )[:top_k]

        results: list[dict[str, Any]] = []
        for rank_idx, doc_id in enumerate(ranked_doc_ids, start=1):
            meta = self.index.doc_metadata.get(doc_id, {})
            raw_doc = self.raw_documents.get(doc_id, {})
            raw_content = raw_doc.get("content", "")
            matched = sorted(set(doc_matched_terms[doc_id]))
            snippet = generate_snippet(
                raw_content or meta.get("title", ""),
                matching_terms=matched,
                window_chars=snippet_chars,
            )

            results.append(
                {
                    "rank": rank_idx,
                    "doc_id": doc_id,
                    "title": meta.get("title") or raw_doc.get("title", ""),
                    "topic_category": meta.get("topic_category") or raw_doc.get("topic_category", ""),
                    "source_url": meta.get("source_url") or raw_doc.get("source_url", ""),
                    "relevance_score": round(doc_scores[doc_id]["cosine_similarity"], 6),
                    "tfidf_dot_product": round(doc_scores[doc_id]["tfidf_dot"], 6),
                    "matching_terms": matched,
                    "snippet": snippet,
                }
            )
        ranking_ms = (time.perf_counter() - t3) * 1000.0
        total_ms = (time.perf_counter() - total_start) * 1000.0

        return SearchResponse(
            query=query,
            processed_terms=processed_terms,
            known_terms=known_terms,
            unknown_terms=unknown_terms,
            results=results,
            metrics={
                "preprocessing_time_ms": round(preproc_ms, 4),
                "candidate_retrieval_time_ms": round(retrieval_ms, 4),
                "tfidf_scoring_time_ms": round(scoring_ms, 4),
                "ranking_time_ms": round(ranking_ms, 4),
                "total_execution_time_ms": round(total_ms, 4),
                "query_term_count": len(processed_terms),
                "known_term_count": len(known_terms),
                "candidate_document_count": len(doc_matched_terms),
                "returned_document_count": len(results),
            },
        )


def search_documents(
    query: str,
    top_k: int = 10,
    index_path: Path = INVERTED_INDEX_PATH,
    raw_documents_path: Path = RAW_DOCUMENTS_PATH,
) -> SearchResponse:
    """Convenience function to load disk artifacts and execute a ranked search."""
    engine = MiniSearchEngine.from_disk(
        index_path=index_path,
        raw_documents_path=raw_documents_path,
    )
    return engine.search(query=query, top_k=top_k)


def main() -> None:
    """CLI verification over sample queries on the 107-document Wikipedia corpus."""
    engine = MiniSearchEngine.from_disk()
    sample_queries = [
        "inverted index",
        "machine learning gradient descent",
        "hash table time complexity",
        "mysql database acid transaction",
        "artificial intelligence neural network",
    ]
    print("=" * 76)
    print("MINI SEARCH ENGINE — PHASE 3 TF-IDF SEARCH VERIFICATION")
    print("=" * 76)
    for q in sample_queries:
        resp = engine.search(q, top_k=5)
        print(f"\nQuery: {q!r} | Terms: {resp.known_terms} | Metrics: {resp.metrics}")
        for r in resp.results:
            print(
                f"  #{r['rank']} [{r['doc_id']}] {r['title']} "
                f"(score={r['relevance_score']:.6f}, matched={r['matching_terms']})"
            )
            print(f"     Snippet: {r['snippet']}")


if __name__ == "__main__":
    main()
