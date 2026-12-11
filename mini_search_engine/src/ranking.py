"""
Custom TF-IDF weighting and cosine similarity ranking for Project 2: Mini Search Engine.

Implemented from scratch using Python dictionaries, math.log, and math.sqrt
on top of the custom Hash-Map InvertedIndex (no scikit-learn TfidfVectorizer
or external search engine APIs).

Formulas:
    TF(t, d) = frequency of term t in document d / total tokens in document d
    IDF(t)   = log((N + 1) / (DF(t) + 1)) + 1
    TF-IDF(t, d) = TF(t, d) * IDF(t)
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Iterable

from mini_search_engine.src.indexing import InvertedIndex


def compute_tf(term_frequency: int, total_tokens: int) -> float:
    """Compute normalized term frequency TF(t, d) = freq(t, d) / len(d)."""
    if total_tokens <= 0 or term_frequency <= 0:
        return 0.0
    return float(term_frequency) / float(total_tokens)


def compute_idf(total_docs: int, doc_frequency: int) -> float:
    """
    Compute smoothed inverse document frequency:
        IDF(t) = log((N + 1) / (DF(t) + 1)) + 1
    """
    if total_docs <= 0:
        return 0.0
    safe_df = max(0, int(doc_frequency))
    return math.log((float(total_docs) + 1.0) / (float(safe_df) + 1.0)) + 1.0


def compute_tfidf(tf: float, idf: float) -> float:
    """Compute TF-IDF weight = TF(t, d) * IDF(t)."""
    if tf <= 0.0 or idf <= 0.0:
        return 0.0
    return float(tf) * float(idf)


def vector_l2_norm(vector: dict[str, float]) -> float:
    """Compute Euclidean (L2) norm of a sparse term-weight dictionary."""
    if not vector:
        return 0.0
    sum_sq = sum(weight * weight for weight in vector.values())
    return math.sqrt(sum_sq)


def cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    """
    Compute cosine similarity between two sparse term-weight vectors.

    Returns 0.0 safely if either vector has zero L2 norm.
    """
    if not vec_a or not vec_b:
        return 0.0

    norm_a = vector_l2_norm(vec_a)
    norm_b = vector_l2_norm(vec_b)
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0

    # Iterate over the smaller sparse vector for efficiency
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a

    dot = sum(weight * vec_b.get(term, 0.0) for term, weight in vec_a.items())
    if dot <= 0.0:
        return 0.0
    score = dot / (norm_a * norm_b)
    # Clamp tiny floating-point overshoot (e.g., 1.0000000000000002 -> 1.0)
    return min(max(score, 0.0), 1.0)


class TFIDFRanker:
    """
    Custom TF-IDF scorer & cosine similarity ranker over an InvertedIndex.

    Precomputes IDF weights for all vocabulary terms and L2 document vector
    norms once at initialization so query scoring touches only postings of
    matching query terms.
    """

    def __init__(self, index: InvertedIndex) -> None:
        self.index = index
        self.num_docs: int = len(index.doc_lengths)
        self.idf: dict[str, float] = {}
        self.doc_norms: dict[str, float] = {}
        self._precompute_idf_and_doc_norms()

    def _precompute_idf_and_doc_norms(self) -> None:
        """Precompute smoothed IDF(t) and L2 norm ||v_d||_2 for every indexed document."""
        self.idf.clear()
        self.doc_norms = {doc_id: 0.0 for doc_id in self.index.doc_lengths}

        if self.num_docs == 0:
            return

        doc_sum_sq: dict[str, float] = {doc_id: 0.0 for doc_id in self.index.doc_lengths}
        for term, postings in self.index.index.items():
            df = self.index.get_document_frequency(term)
            term_idf = compute_idf(self.num_docs, df)
            self.idf[term] = term_idf

            for doc_id, positions in postings.items():
                doc_len = self.index.doc_lengths.get(doc_id, 0)
                tf = compute_tf(len(positions), doc_len)
                w = compute_tfidf(tf, term_idf)
                doc_sum_sq[doc_id] += w * w

        self.doc_norms = {
            doc_id: math.sqrt(sq_sum) for doc_id, sq_sum in doc_sum_sq.items()
        }

    def get_idf(self, term: str) -> float:
        """Return precomputed IDF(t), or compute smoothly if term is unseen."""
        if term in self.idf:
            return self.idf[term]
        return compute_idf(self.num_docs, 0)

    def get_document_tfidf_vector(self, doc_id: str) -> dict[str, float]:
        """Construct the sparse TF-IDF weight vector for an indexed document."""
        doc_len = self.index.doc_lengths.get(doc_id, 0)
        if doc_len <= 0:
            return {}

        vector: dict[str, float] = {}
        for term, postings in self.index.index.items():
            positions = postings.get(doc_id)
            if positions:
                tf = compute_tf(len(positions), doc_len)
                vector[term] = compute_tfidf(tf, self.idf[term])
        return vector

    def compute_query_vector(
        self,
        query_tokens: Iterable[str],
    ) -> tuple[dict[str, float], list[str], list[str]]:
        """
        Build a sparse TF-IDF vector for preprocessed query tokens.

        Unknown terms (not in the inverted index) are ignored safely.
        Returns (query_vector, known_unique_terms, unknown_unique_terms).
        """
        tokens = [str(tok) for tok in query_tokens if str(tok).strip()]
        if not tokens:
            return {}, [], []

        counts = Counter(tokens)
        known_terms: list[str] = []
        unknown_terms: list[str] = []
        for term in counts:
            if self.index.get_document_frequency(term) > 0:
                known_terms.append(term)
            else:
                unknown_terms.append(term)

        if not known_terms:
            return {}, [], unknown_terms

        # Normalize query TF over known query tokens so unknown terms do not distort norm
        total_known_occ = sum(counts[t] for t in known_terms)
        query_vector: dict[str, float] = {}
        for term in known_terms:
            q_tf = compute_tf(counts[term], total_known_occ)
            query_vector[term] = compute_tfidf(q_tf, self.get_idf(term))

        return query_vector, known_terms, unknown_terms

    def score_candidates(
        self,
        query_vector: dict[str, float],
        candidate_postings: dict[str, dict[str, list[int]]],
    ) -> dict[str, dict[str, float]]:
        """
        Compute cosine similarity and raw TF-IDF dot score for candidate documents.

        Uses only postings of matching query terms (no full-corpus scan).
        """
        if not query_vector or not candidate_postings:
            return {}

        query_norm = vector_l2_norm(query_vector)
        if query_norm <= 0.0:
            return {}

        dot_products: dict[str, float] = {}
        for term, q_weight in query_vector.items():
            postings = candidate_postings.get(term, {})
            term_idf = self.get_idf(term)
            for doc_id, positions in postings.items():
                doc_len = self.index.doc_lengths.get(doc_id, 0)
                d_tf = compute_tf(len(positions), doc_len)
                d_weight = compute_tfidf(d_tf, term_idf)
                dot_products[doc_id] = dot_products.get(doc_id, 0.0) + (q_weight * d_weight)

        scores: dict[str, dict[str, float]] = {}
        for doc_id, dot in dot_products.items():
            doc_norm = self.doc_norms.get(doc_id, 0.0)
            if doc_norm <= 0.0 or dot <= 0.0:
                cos_sim = 0.0
            else:
                cos_sim = min(max(dot / (query_norm * doc_norm), 0.0), 1.0)
            scores[doc_id] = {
                "cosine_similarity": cos_sim,
                "tfidf_dot": dot,
            }
        return scores
