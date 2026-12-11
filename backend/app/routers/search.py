"""
Mini Search Engine (DSA I & DSA II) endpoints for Student Profiles and Wikipedia Articles.
"""

from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter

from backend.app.dependencies.services import (
    get_student_search_engine,
    get_wiki_search_engine,
    rebuild_all_search_indexes,
)
from backend.app.schemas.models import StudentSearchRequest, WikipediaSearchRequest
from database.repositories.student_repository import log_audit_event

router = APIRouter(prefix="/api/search", tags=["search"])


@router.post("/students")
def search_student_profiles(payload: StudentSearchRequest) -> dict:
    """Run both DSA II (TF-IDF Cosine) and DSA I (Keyword Match) over indexed student profiles."""
    engine = get_student_search_engine()
    tfidf_res = engine.search_tfidf(
        query=payload.query,
        top_k=payload.top_k,
        branch=payload.branch,
        college_tier=payload.college_tier,
        placement_status=payload.placement_status,
        filter_stopwords=payload.filter_stopwords,
    )
    kw_res = engine.search_keyword_match(
        query=payload.query,
        top_k=payload.top_k,
        branch=payload.branch,
        college_tier=payload.college_tier,
        placement_status=payload.placement_status,
        filter_stopwords=payload.filter_stopwords,
    )
    return {
        "query": payload.query,
        "filter_stopwords": payload.filter_stopwords,
        "indexed_documents": len(engine.index.doc_lengths),
        "unique_terms": len(engine.index.index),
        "tfidf": tfidf_res,
        "keyword_match": kw_res,
    }


@router.post("/wikipedia")
def search_wikipedia_articles(payload: WikipediaSearchRequest) -> dict:
    """Search the 107-article genuine Wikipedia corpus using our custom TF-IDF search engine."""
    engine = get_wiki_search_engine()
    resp = engine.search(
        query=payload.query,
        top_k=payload.top_k,
        filter_stopwords=payload.filter_stopwords,
    )
    return {
        "indexed_documents": len(engine.index.doc_lengths),
        "unique_terms": len(engine.index.index),
        **asdict(resp),
    }


@router.post("/rebuild")
def rebuild_search_indexes() -> dict:
    """Rebuild the Student Profile and Wikipedia inverted indexes cleanly."""
    res = rebuild_all_search_indexes()
    log_audit_event("search", "rebuild_inverted_indexes", res, status="SUCCESS")
    return {"status": "rebuilt", **res}
