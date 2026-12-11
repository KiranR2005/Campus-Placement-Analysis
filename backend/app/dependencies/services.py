"""
Shared singleton caches, DataFrame JSON sanitation, and dataset/search loaders
reusing existing SQLite repositories and Mini Search Engine instances.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

from database.repositories.student_repository import (
    get_active_students_df,
    get_active_version_id,
    seed_initial_synthetic_database,
)
from database.sqlite_connection import DEFAULT_SQLITE_DB_PATH, initialize_sqlite_database
from mini_search_engine.src.search import MiniSearchEngine
from mini_search_engine.src.student_search import StudentProfileSearchEngine


PROJECT_ROOT = Path(__file__).resolve().parents[3]

_WIKI_ENGINE: MiniSearchEngine | None = None
_STUDENT_ENGINE: StudentProfileSearchEngine | None = None
_STUDENT_ENGINE_VERSION_ID: int | None = None


def df_to_json_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a DataFrame to RFC-8259 compliant JSON records (NaN/inf -> None)."""
    if df.empty:
        return []
    records = df.astype(object).where(pd.notna(df), None).to_dict(orient="records")
    cleaned: list[dict[str, Any]] = []
    for row in records:
        clean_row: dict[str, Any] = {}
        for k, v in row.items():
            if hasattr(v, "item"):
                v = v.item()
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                v = None
            clean_row[str(k)] = v
        cleaned.append(clean_row)
    return cleaned


def get_active_df(db_path: Path = DEFAULT_SQLITE_DB_PATH) -> pd.DataFrame:
    """Return active SQLite DataFrame, initializing & seeding on first access if needed."""
    if not db_path.exists():
        initialize_sqlite_database(db_path=db_path)
        seed_initial_synthetic_database(db_path=db_path)
    df = get_active_students_df(db_path=db_path)
    if df.empty:
        seed_initial_synthetic_database(db_path=db_path)
        df = get_active_students_df(db_path=db_path)
    return df


def get_wiki_search_engine() -> MiniSearchEngine:
    """Return cached Wikipedia MiniSearchEngine instance."""
    global _WIKI_ENGINE
    if _WIKI_ENGINE is None:
        _WIKI_ENGINE = MiniSearchEngine.from_disk()
    return _WIKI_ENGINE


def get_student_search_engine(force_rebuild: bool = False) -> StudentProfileSearchEngine:
    """Return cached StudentProfileSearchEngine keyed by active SQLite version_id."""
    global _STUDENT_ENGINE, _STUDENT_ENGINE_VERSION_ID
    active_vid = get_active_version_id()
    if force_rebuild or _STUDENT_ENGINE is None or _STUDENT_ENGINE_VERSION_ID != active_vid:
        df = get_active_df()
        _STUDENT_ENGINE = StudentProfileSearchEngine(df)
        _STUDENT_ENGINE_VERSION_ID = active_vid
    return _STUDENT_ENGINE


def rebuild_all_search_indexes() -> dict[str, Any]:
    """Rebuild both the student-profile index and Wikipedia index caches."""
    global _WIKI_ENGINE
    _WIKI_ENGINE = MiniSearchEngine.from_disk()
    student_eng = get_student_search_engine(force_rebuild=True)
    return {
        "wikipedia_documents": len(_WIKI_ENGINE.index.doc_lengths),
        "wikipedia_terms": len(_WIKI_ENGINE.index.index),
        "student_profiles": len(student_eng.index.doc_lengths),
        "student_terms": len(student_eng.index.index),
        "student_build_time_sec": round(student_eng.build_time_sec, 6),
    }
