"""
Controlled Agentic AI Workspace with Tool Registry, Input Validation, Explicit
Approval Controls for Sensitive Operations, and Audit Logging (Phase 13).

Never executes arbitrary code or destructive unvalidated SQL.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from database.backup import backup_sqlite_database
from database.repositories.student_repository import (
    delete_dataset_version,
    get_active_students_df,
    log_audit_event,
    rollback_to_version,
)
from database.sqlite_connection import DEFAULT_SQLITE_DB_PATH, execute_readonly_sql
from mini_search_engine.src.student_search import StudentProfileSearchEngine
from src.analytics.extended_analytics import compute_all_extended_analytics
from src.data_management.quality import assess_data_quality
from src.exports.report_exporter import export_dataframe_csv_bytes
from src.ml.extended_classification import (
    EXTENDED_CLF_METADATA_PATH,
    train_and_evaluate_extended_classifiers,
)
from src.ml.salary_evaluate import SALARY_METADATA_PATH, evaluate_salary_models
from src.skill_gap.analyzer import analyze_student_skill_gap


@dataclass(frozen=True)
class AgentToolSpec:
    """Declarative specification for an allowed tool in the Agentic Workspace."""

    name: str
    description: str
    requires_approval: bool
    required_params: tuple[str, ...]
    handler: Callable[[dict[str, Any], Path], dict[str, Any]]


def _tool_dataset_profile(params: dict[str, Any], db_path: Path) -> dict[str, Any]:
    df = get_active_students_df(db_path=db_path)
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "branches": df["branch"].value_counts().to_dict() if not df.empty else {},
        "placement_counts": df["placement_status"].value_counts().to_dict() if not df.empty else {},
    }


def _tool_data_quality(params: dict[str, Any], db_path: Path) -> dict[str, Any]:
    df = get_active_students_df(db_path=db_path)
    q = assess_data_quality(df)
    return {
        "quality_score": q["quality_score"],
        "grade": q["grade"],
        "duplicate_rows": q["duplicate_rows"],
        "unexpected_nulls": q["unexpected_nulls"],
        "total_iqr_outliers": q["total_iqr_outliers"],
    }


def _tool_sql_analytics(params: dict[str, Any], db_path: Path) -> dict[str, Any]:
    sql = str(params.get("sql") or (
        "SELECT branch, COUNT(*) AS total, "
        "SUM(CASE WHEN placement_status='Placed' THEN 1 ELSE 0 END) AS placed "
        "FROM student_records GROUP BY branch ORDER BY placed DESC"
    ))
    res_df = execute_readonly_sql(sql, db_path=db_path)
    return {"row_count": len(res_df), "rows": res_df.head(25).to_dict(orient="records")}


def _tool_placement_analytics(params: dict[str, Any], db_path: Path) -> dict[str, Any]:
    df = get_active_students_df(db_path=db_path)
    out = compute_all_extended_analytics(df)
    return {"kpis": out["kpis"], "by_branch": out["by_branch"].to_dict(orient="records")}


def _tool_model_evaluation(params: dict[str, Any], db_path: Path) -> dict[str, Any]:
    clf = json.loads(EXTENDED_CLF_METADATA_PATH.read_text(encoding="utf-8")) if EXTENDED_CLF_METADATA_PATH.exists() else {}
    sal = json.loads(SALARY_METADATA_PATH.read_text(encoding="utf-8")) if SALARY_METADATA_PATH.exists() else {}
    return {
        "classification_best": clf.get("best_model_name"),
        "classification_metrics": clf.get("metrics", []),
        "salary_best": sal.get("best_model_name"),
        "salary_metrics": sal.get("metrics", []),
    }


def _tool_student_search(params: dict[str, Any], db_path: Path) -> dict[str, Any]:
    query = str(params.get("query", "")).strip()
    if not query:
        raise ValueError("Parameter 'query' is required for student_search.")
    top_k = int(params.get("top_k", 5))
    df = get_active_students_df(db_path=db_path)
    eng = StudentProfileSearchEngine(df)
    res = eng.search_tfidf(query=query, top_k=top_k)
    return {"total_hits": res["total_hits"], "results": res["results"]}


def _tool_skill_gap(params: dict[str, Any], db_path: Path) -> dict[str, Any]:
    df = get_active_students_df(db_path=db_path)
    profile = {
        "target_role": params.get("target_role", "Software Engineer"),
        "branch": params.get("branch", "CSE"),
        "skills": params.get("skills", "Python, SQL"),
        "cgpa": float(params.get("cgpa", 7.5)),
        "coding_score": float(params.get("coding_score", 70.0)),
        "communication_score": float(params.get("communication_score", 70.0)),
        "aptitude_score": float(params.get("aptitude_score", 70.0)),
    }
    return analyze_student_skill_gap(profile, df)


def _tool_generate_report(params: dict[str, Any], db_path: Path) -> dict[str, Any]:
    df = get_active_students_df(db_path=db_path)
    csv_bytes = export_dataframe_csv_bytes(df.head(500))
    return {"exported_rows": min(500, len(df)), "csv_bytes_len": len(csv_bytes)}


def _tool_backup_db(params: dict[str, Any], db_path: Path) -> dict[str, Any]:
    return backup_sqlite_database(db_path=db_path)


def _tool_rollback_version(params: dict[str, Any], db_path: Path) -> dict[str, Any]:
    vid = int(params["version_id"])
    return rollback_to_version(version_id=vid, db_path=db_path)


def _tool_retrain_models(params: dict[str, Any], db_path: Path) -> dict[str, Any]:
    df = get_active_students_df(db_path=db_path)
    clf = train_and_evaluate_extended_classifiers(df=df, db_path=db_path)
    sal = evaluate_salary_models(db_path=db_path)
    return {
        "best_classifier": clf["best_model_name"],
        "best_regressor": sal["best_model_name"],
    }


def _tool_delete_version(params: dict[str, Any], db_path: Path) -> dict[str, Any]:
    vid = int(params["version_id"])
    deleted = delete_dataset_version(version_id=vid, db_path=db_path)
    return {"deleted_version_id": vid, "deleted": deleted}


AGENT_TOOL_REGISTRY: dict[str, AgentToolSpec] = {
    "dataset_profile": AgentToolSpec(
        "dataset_profile", "Summarize active dataset shape, branches, and placement counts.", False, (), _tool_dataset_profile
    ),
    "data_quality_check": AgentToolSpec(
        "data_quality_check", "Compute rule-based 0-100 data quality score and IQR outliers.", False, (), _tool_data_quality
    ),
    "sql_analytics": AgentToolSpec(
        "sql_analytics", "Run a validated read-only SELECT query on SQLite.", False, (), _tool_sql_analytics
    ),
    "placement_analytics": AgentToolSpec(
        "placement_analytics", "Compute placement KPIs and branch breakdowns.", False, (), _tool_placement_analytics
    ),
    "model_evaluation": AgentToolSpec(
        "model_evaluation", "Inspect classification and salary regression metrics.", False, (), _tool_model_evaluation
    ),
    "student_search": AgentToolSpec(
        "student_search", "Search student profiles using custom TF-IDF inverted index.", False, ("query",), _tool_student_search
    ),
    "skill_gap_analysis": AgentToolSpec(
        "skill_gap_analysis", "Evaluate student skills & readiness against placed role peers.", False, (), _tool_skill_gap
    ),
    "generate_report_summary": AgentToolSpec(
        "generate_report_summary", "Generate downloadable report summary bytes.", False, (), _tool_generate_report
    ),
    # Sensitive operations ALWAYS require explicit user approval
    "backup_database": AgentToolSpec(
        "backup_database", "Create a hot SQLite database backup (sensitive write operation).", True, (), _tool_backup_db
    ),
    "rollback_dataset_version": AgentToolSpec(
        "rollback_dataset_version", "Switch active dataset version in SQLite (requires approval).", True, ("version_id",), _tool_rollback_version
    ),
    "retrain_models": AgentToolSpec(
        "retrain_models", "Retrain and overwrite saved classification & salary pipelines (requires approval).", True, (), _tool_retrain_models
    ),
    "delete_dataset_version": AgentToolSpec(
        "delete_dataset_version", "Permanently delete an inactive dataset version (requires approval).", True, ("version_id",), _tool_delete_version
    ),
}


def plan_agent_workflow(task_instruction: str) -> list[dict[str, Any]]:
    """Deterministically interpret a natural-language task into a planned tool sequence."""
    text = task_instruction.lower().strip()
    if not text:
        raise ValueError("Task instruction cannot be empty.")

    steps: list[dict[str, Any]] = []
    if any(k in text for k in ("profile", "overview", "dataset")):
        steps.append({"tool": "dataset_profile", "params": {}})
    if "quality" in text or "outlier" in text:
        steps.append({"tool": "data_quality_check", "params": {}})
    if "sql" in text:
        steps.append({"tool": "sql_analytics", "params": {}})
    if "analytics" in text or "branch" in text or "placement rate" in text:
        steps.append({"tool": "placement_analytics", "params": {}})
    if "model" in text or "accuracy" in text or "evaluat" in text:
        steps.append({"tool": "model_evaluation", "params": {}})
    if "search" in text or "find student" in text:
        steps.append({"tool": "student_search", "params": {"query": "python machine learning", "top_k": 5}})
    if "skill" in text or "gap" in text or "readiness" in text:
        steps.append({"tool": "skill_gap_analysis", "params": {"target_role": "Software Engineer", "skills": "Python, SQL, Git"}})
    if "report" in text or "export" in text:
        steps.append({"tool": "generate_report_summary", "params": {}})
    if "backup" in text:
        steps.append({"tool": "backup_database", "params": {}})
    if "retrain" in text:
        steps.append({"tool": "retrain_models", "params": {}})
    if "delete" in text:
        steps.append({"tool": "delete_dataset_version", "params": {}})
    if "rollback" in text:
        steps.append({"tool": "rollback_dataset_version", "params": {}})

    if not steps:
        steps = [
            {"tool": "dataset_profile", "params": {}},
            {"tool": "placement_analytics", "params": {}},
        ]
    return steps


def execute_agent_tool(
    tool_name: str,
    params: dict[str, Any] | None = None,
    approved: bool = False,
    db_path: Path = DEFAULT_SQLITE_DB_PATH,
) -> dict[str, Any]:
    """
    Validate inputs, enforce explicit approval on sensitive operations, execute,
    and log execution history to SQLite audit_events.
    """
    if tool_name not in AGENT_TOOL_REGISTRY:
        raise ValueError(f"Unknown or disallowed tool: {tool_name!r}")

    spec = AGENT_TOOL_REGISTRY[tool_name]
    clean_params = dict(params or {})

    missing = [p for p in spec.required_params if p not in clean_params or clean_params[p] in ("", None)]
    if missing:
        raise ValueError(f"Tool {tool_name!r} missing required parameter(s): {missing}")

    if spec.requires_approval and not approved:
        if db_path.exists():
            log_audit_event(
                "agent",
                f"blocked_unapproved:{tool_name}",
                {"tool": tool_name, "requires_approval": True},
                status="PENDING_APPROVAL",
                db_path=db_path,
            )
        return {
            "tool": tool_name,
            "status": "PENDING_APPROVAL",
            "requires_approval": True,
            "message": f"Sensitive operation {tool_name!r} requires explicit user approval before execution.",
            "output": None,
        }

    t0 = time.perf_counter()
    try:
        output = spec.handler(clean_params, db_path)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if db_path.exists():
            log_audit_event(
                "agent",
                f"executed:{tool_name}",
                {"tool": tool_name, "duration_ms": elapsed_ms},
                status="SUCCESS",
                db_path=db_path,
            )
        return {
            "tool": tool_name,
            "status": "SUCCESS",
            "requires_approval": spec.requires_approval,
            "duration_ms": elapsed_ms,
            "output": output,
        }
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if db_path.exists():
            log_audit_event(
                "agent",
                f"failed:{tool_name}",
                {"tool": tool_name, "error": str(exc)},
                status="FAILED",
                db_path=db_path,
            )
        return {
            "tool": tool_name,
            "status": "FAILED",
            "requires_approval": spec.requires_approval,
            "duration_ms": elapsed_ms,
            "error": str(exc),
            "output": None,
        }
