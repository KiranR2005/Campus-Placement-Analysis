"""
System Monitoring, Health Diagnostics & Secret-Safe Audit Logs (Phase 14).
"""

from __future__ import annotations

import platform
import re
from pathlib import Path
from typing import Any

import pandas as pd

from dashboard.components.data_loader import check_mysql_availability
from database.sqlite_connection import (
    DEFAULT_SQLITE_DB_PATH,
    check_sqlite_health,
    execute_readonly_sql,
)
from mini_search_engine.src.indexing import INVERTED_INDEX_PATH
from src.ai.hf_assistant import load_huggingface_config
from src.ml.extended_classification import EXTENDED_CLF_METADATA_PATH
from src.ml.salary_evaluate import SALARY_METADATA_PATH


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"

SECRET_REDACT_PATTERN = re.compile(
    r"(hf_[A-Za-z0-9]{10,}|password['\"]?\s*[:=]\s*['\"]?[^'\"\s,}]+)",
    flags=re.IGNORECASE,
)


def redact_secrets(text: str) -> str:
    """Redact potential tokens or passwords before displaying log details."""
    return SECRET_REDACT_PATTERN.sub("***REDACTED***", str(text))


def get_system_health_snapshot(
    db_path: Path = DEFAULT_SQLITE_DB_PATH,
) -> dict[str, Any]:
    """Collect non-intrusive health status across DBs, ML artifacts, search, and AI."""
    sqlite_health = check_sqlite_health(db_path=db_path)
    mysql_ok, mysql_msg = check_mysql_availability()
    hf_cfg = load_huggingface_config()

    expected_models = [
        "logistic_regression_pipeline.joblib",
        "decision_tree_pipeline.joblib",
        "random_forest_pipeline.joblib",
        "extended_clf_logistic_regression.joblib",
        "extended_clf_decision_tree.joblib",
        "extended_clf_random_forest.joblib",
        "salary_linear_regression_pipeline.joblib",
        "salary_decision_tree_regressor_pipeline.joblib",
        "salary_random_forest_regressor_pipeline.joblib",
    ]
    model_status = {name: (MODELS_DIR / name).exists() for name in expected_models}

    return {
        "application_healthy": bool(sqlite_health.get("healthy", False)),
        "python_version": platform.python_version(),
        "sqlite": sqlite_health,
        "mysql": {"available": mysql_ok, "message": mysql_msg},
        "models_available_count": sum(1 for ok in model_status.values() if ok),
        "models_total_expected": len(expected_models),
        "model_files": model_status,
        "extended_clf_metadata_ready": EXTENDED_CLF_METADATA_PATH.exists(),
        "salary_metadata_ready": SALARY_METADATA_PATH.exists(),
        "wiki_search_index_ready": INVERTED_INDEX_PATH.exists(),
        "huggingface": {"configured": hf_cfg["configured"], "model": hf_cfg["model"]},
    }


def get_audit_logs(
    category: str | None = None,
    limit: int = 200,
    db_path: Path = DEFAULT_SQLITE_DB_PATH,
) -> pd.DataFrame:
    """Query audit_events safely in read-only mode with secret redaction."""
    if not db_path.exists():
        return pd.DataFrame(columns=["event_id", "timestamp_utc", "category", "action", "status", "details_json"])

    if category and category != "All":
        df = execute_readonly_sql(
            """
            SELECT event_id, timestamp_utc, category, action, status, details_json
            FROM audit_events
            WHERE category = ?
            ORDER BY event_id DESC
            LIMIT ?
            """,
            params=(category, int(limit)),
            db_path=db_path,
        )
    else:
        df = execute_readonly_sql(
            """
            SELECT event_id, timestamp_utc, category, action, status, details_json
            FROM audit_events
            ORDER BY event_id DESC
            LIMIT ?
            """,
            params=(int(limit),),
            db_path=db_path,
        )

    if not df.empty and "details_json" in df.columns:
        df["details_json"] = df["details_json"].apply(redact_secrets)
    return df


def get_model_evaluation_history(db_path: Path = DEFAULT_SQLITE_DB_PATH) -> pd.DataFrame:
    """Retrieve persisted model training & evaluation runs from SQLite."""
    if not db_path.exists():
        return pd.DataFrame()
    return execute_readonly_sql(
        """
        SELECT run_id, model_task, model_name, dataset_version_id, metrics_json, is_default, trained_at
        FROM model_metadata
        ORDER BY run_id DESC
        """,
        db_path=db_path,
    )
