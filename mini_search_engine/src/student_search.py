"""
Separate Student-Profile Inverted Index & Search Engine (Phase 9).

Reuses our custom Hash-Map InvertedIndex, TFIDFRanker, and unified text
preprocessing over validated student profiles (separate from the Wikipedia corpus).
Supports both DSA II (TF-IDF Cosine Ranking) and DSA I (Simple Keyword Match)
for transparent comparison, plus branch/tier/placement filters.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd

from database.repositories.student_repository import get_active_students_df
from database.sqlite_connection import DEFAULT_SQLITE_DB_PATH
from mini_search_engine.src.indexing import InvertedIndex
from mini_search_engine.src.preprocessing import PreprocessorConfig, preprocess_text
from mini_search_engine.src.ranking import TFIDFRanker
from src.data_management.dataset_generator import SYNTHETIC_CSV_PATH


PROJECT2_ROOT = Path(__file__).resolve().parents[1]
STUDENT_INDEX_PATH = PROJECT2_ROOT / "data" / "processed" / "student_inverted_index.json"


def _student_row_to_searchable_text(row: pd.Series) -> str:
    """Build searchable text strictly from validated student profile attributes."""
    parts = [
        str(row.get("student_id", "")),
        str(row.get("branch", "")),
        str(row.get("college_tier", "")),
        str(row.get("target_role", "")),
        str(row.get("skills", "")).replace(",", " "),
        str(row.get("placement_status", "")),
        f"cgpa {row.get('cgpa', '')}",
        f"internships {row.get('internships', '')}",
        f"projects {row.get('projects', '')}",
    ]
    if pd.notna(row.get("company_name")):
        parts.append(str(row["company_name"]))
    if pd.notna(row.get("company_type")):
        parts.append(str(row["company_type"]))
    return " ".join(parts)


class StudentProfileSearchEngine:
    """Custom Hash-Map + TF-IDF search engine over validated student profiles."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.copy()
        self.index = InvertedIndex()
        self.profiles_by_id: dict[str, dict[str, Any]] = {}
        self.build_time_sec = self._build_index()
        self.ranker = TFIDFRanker(self.index)

    def _build_index(self) -> float:
        processed_docs: list[dict[str, Any]] = []
        for _, row in self.df.iterrows():
            sid = str(row["student_id"])
            searchable = _student_row_to_searchable_text(row)
            tokens = preprocess_text(searchable)
            if not tokens:
                tokens = [sid.lower()]
            profile = row.to_dict()
            self.profiles_by_id[sid] = profile
            processed_docs.append(
                {
                    "doc_id": sid,
                    "title": f"{sid} - {row.get('target_role', '')} ({row.get('branch', '')})",
                    "topic_category": str(row.get("branch", "")),
                    "source": "Active Student Dataset",
                    "source_url": "",
                    "raw_word_count": len(searchable.split()),
                    "tokens": tokens,
                }
            )
        return self.index.build_from_documents(processed_docs)

    @classmethod
    def from_active_dataset(
        cls,
        db_path: Path = DEFAULT_SQLITE_DB_PATH,
    ) -> "StudentProfileSearchEngine":
        """Load active dataset from SQLite (or CSV fallback) and index profiles."""
        df = get_active_students_df(db_path=db_path)
        if df.empty:
            df = pd.read_csv(SYNTHETIC_CSV_PATH)
        return cls(df)

    def _passes_filters(
        self,
        profile: dict[str, Any],
        branch: str | None,
        college_tier: str | None,
        placement_status: str | None,
    ) -> bool:
        if branch and branch != "All" and profile.get("branch") != branch:
            return False
        if college_tier and college_tier != "All" and profile.get("college_tier") != college_tier:
            return False
        if (
            placement_status
            and placement_status != "All"
            and profile.get("placement_status") != placement_status
        ):
            return False
        return True

    def search_tfidf(
        self,
        query: str,
        top_k: int = 10,
        branch: str | None = None,
        college_tier: str | None = None,
        placement_status: str | None = None,
        filter_stopwords: bool = True,
    ) -> dict[str, Any]:
        """Rank matching student profiles using custom TF-IDF + cosine similarity."""
        t0 = time.perf_counter()
        terms = preprocess_text(query, config=PreprocessorConfig(remove_stopwords=filter_stopwords))
        q_vec, known_terms, unknown_terms = self.ranker.compute_query_vector(terms)

        candidate_postings: dict[str, dict[str, list[int]]] = {}
        matched_terms: dict[str, list[str]] = {}
        for term in known_terms:
            postings = self.index.lookup(term)
            filtered_postings = {
                sid: pos
                for sid, pos in postings.items()
                if self._passes_filters(
                    self.profiles_by_id[sid], branch, college_tier, placement_status
                )
            }
            if filtered_postings:
                candidate_postings[term] = filtered_postings
                for sid in filtered_postings:
                    matched_terms.setdefault(sid, []).append(term)

        scores = self.ranker.score_candidates(q_vec, candidate_postings)
        ranked_ids = sorted(
            scores.keys(),
            key=lambda sid: (
                -round(scores[sid]["cosine_similarity"], 12),
                -len(matched_terms.get(sid, [])),
                sid,
            ),
        )[:top_k]

        results = []
        for rank, sid in enumerate(ranked_ids, start=1):
            prof = self.profiles_by_id[sid]
            results.append(
                {
                    "rank": rank,
                    "student_id": sid,
                    "branch": prof.get("branch"),
                    "college_tier": prof.get("college_tier"),
                    "target_role": prof.get("target_role"),
                    "placement_status": prof.get("placement_status"),
                    "cgpa": prof.get("cgpa"),
                    "coding_score": prof.get("coding_score"),
                    "internships": prof.get("internships"),
                    "projects": prof.get("projects"),
                    "skills": prof.get("skills"),
                    "salary_lpa": prof.get("salary_lpa"),
                    "relevance_score": round(scores[sid]["cosine_similarity"], 6),
                    "matching_terms": sorted(set(matched_terms[sid])),
                }
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        return {
            "mode": "TF-IDF Ranking (DSA II)",
            "query": query,
            "processed_terms": terms,
            "unknown_terms": unknown_terms,
            "total_hits": len(scores),
            "execution_time_ms": elapsed_ms,
            "results": results,
        }

    def search_keyword_match(
        self,
        query: str,
        top_k: int = 10,
        branch: str | None = None,
        college_tier: str | None = None,
        placement_status: str | None = None,
        filter_stopwords: bool = True,
    ) -> dict[str, Any]:
        """DSA I baseline: rank by distinct matched terms then total raw term occurrences."""
        t0 = time.perf_counter()
        terms = list(
            dict.fromkeys(
                preprocess_text(query, config=PreprocessorConfig(remove_stopwords=filter_stopwords))
            )
        )
        hit_stats: dict[str, list[int]] = {}
        matched_terms: dict[str, list[str]] = {}

        for term in terms:
            for sid, pos in self.index.lookup(term).items():
                if not self._passes_filters(
                    self.profiles_by_id[sid], branch, college_tier, placement_status
                ):
                    continue
                if sid not in hit_stats:
                    hit_stats[sid] = [0, 0]
                hit_stats[sid][0] += 1
                hit_stats[sid][1] += len(pos)
                matched_terms.setdefault(sid, []).append(term)

        ranked_ids = sorted(
            hit_stats.keys(),
            key=lambda sid: (-hit_stats[sid][0], -hit_stats[sid][1], sid),
        )[:top_k]

        results = []
        for rank, sid in enumerate(ranked_ids, start=1):
            prof = self.profiles_by_id[sid]
            results.append(
                {
                    "rank": rank,
                    "student_id": sid,
                    "branch": prof.get("branch"),
                    "college_tier": prof.get("college_tier"),
                    "target_role": prof.get("target_role"),
                    "placement_status": prof.get("placement_status"),
                    "cgpa": prof.get("cgpa"),
                    "skills": prof.get("skills"),
                    "matched_term_count": hit_stats[sid][0],
                    "raw_occurrences": hit_stats[sid][1],
                    "matching_terms": sorted(set(matched_terms[sid])),
                }
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        return {
            "mode": "Simple Keyword Match (DSA I)",
            "query": query,
            "processed_terms": terms,
            "total_hits": len(hit_stats),
            "execution_time_ms": elapsed_ms,
            "results": results,
        }
