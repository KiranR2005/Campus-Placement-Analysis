"""
Analytics, KPI, chart-data, and custom builder service wrapping existing Python modules.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from backend.app.dependencies.services import df_to_json_records, get_active_df, get_student_search_engine, get_wiki_search_engine
from src.analytics.extended_analytics import compute_all_extended_analytics
from src.ml.extended_classification import EXTENDED_CLF_METADATA_PATH
from src.ml.salary_evaluate import SALARY_METADATA_PATH


def filter_dataframe(
    df: pd.DataFrame,
    branch: str = "All",
    college_tier: str = "All",
    placement_status: str = "All",
) -> pd.DataFrame:
    """Apply dashboard global filters safely."""
    out = df
    if branch and branch != "All":
        out = out[out["branch"] == branch]
    if college_tier and college_tier != "All":
        out = out[out["college_tier"] == college_tier]
    if placement_status and placement_status != "All":
        out = out[out["placement_status"] == placement_status]
    return out.copy()


def _build_salary_histogram(df: pd.DataFrame) -> list[dict[str, Any]]:
    placed_sal = df.loc[df["placement_status"] == "Placed", "salary_lpa"].dropna()
    if placed_sal.empty:
        return []
    bins = [0, 5, 8, 12, 16, 22, 40]
    labels = ["0-5 LPA", "5-8 LPA", "8-12 LPA", "12-16 LPA", "16-22 LPA", "22+ LPA"]
    binned = pd.cut(placed_sal, bins=bins, labels=labels, include_lowest=True)
    counts = binned.value_counts().reindex(labels, fill_value=0)
    return [{"range": str(idx), "count": int(val)} for idx, val in counts.items()]


def _build_assessment_comparison(df: pd.DataFrame) -> list[dict[str, Any]]:
    metrics = [
        ("coding_score", "Coding Score"),
        ("communication_score", "Communication"),
        ("aptitude_score", "Aptitude"),
        ("resume_score", "Resume Score"),
    ]
    placed = df[df["placement_status"] == "Placed"]
    unplaced = df[df["placement_status"] == "Not Placed"]
    rows = []
    for col, label in metrics:
        rows.append(
            {
                "metric": label,
                "Placed": round(float(placed[col].mean()), 2) if not placed.empty else 0.0,
                "Unplaced": round(float(unplaced[col].mean()), 2) if not unplaced.empty else 0.0,
            }
        )
    return rows


def get_ml_summary_payload() -> dict[str, Any]:
    """Read persisted extended classification and salary regression metadata."""
    clf_meta = (
        json.loads(EXTENDED_CLF_METADATA_PATH.read_text(encoding="utf-8"))
        if EXTENDED_CLF_METADATA_PATH.exists()
        else {}
    )
    sal_meta = (
        json.loads(SALARY_METADATA_PATH.read_text(encoding="utf-8"))
        if SALARY_METADATA_PATH.exists()
        else {}
    )
    best_clf_key = clf_meta.get("best_model_key", "logistic_regression")
    best_clf_row = next(
        (m for m in clf_meta.get("metrics", []) if m.get("model_key") == best_clf_key),
        {},
    )
    best_sal_key = sal_meta.get("best_model_key", "linear_regression")
    best_sal_row = next(
        (m for m in sal_meta.get("metrics", []) if m.get("model_key") == best_sal_key),
        {},
    )
    cms = clf_meta.get("confusion_matrices", {}).get(best_clf_key, [[0, 0], [0, 0]])
    return {
        "best_classifier": clf_meta.get("best_model_name", "N/A"),
        "classifier_test_accuracy": best_clf_row.get("test_accuracy", 0.0),
        "classifier_cv_auc": best_clf_row.get("cv_roc_auc_mean", 0.0),
        "classifier_metrics": clf_meta.get("metrics", []),
        "confusion_matrix": cms,
        "best_regressor": sal_meta.get("best_model_name", "N/A"),
        "salary_test_r2": best_sal_row.get("test_r2", 0.0),
        "salary_test_mae": best_sal_row.get("test_mae", 0.0),
        "salary_test_rmse": best_sal_row.get("test_rmse", 0.0),
        "salary_metrics": sal_meta.get("metrics", []),
    }


def get_dashboard_summary(
    branch: str = "All",
    college_tier: str = "All",
    placement_status: str = "All",
) -> dict[str, Any]:
    """Compute complete filtered dashboard KPIs, charts, companies, and ML summary."""
    base_df = get_active_df()
    fdf = filter_dataframe(base_df, branch=branch, college_tier=college_tier, placement_status=placement_status)
    ml_summary = get_ml_summary_payload()

    student_eng = get_student_search_engine()
    wiki_eng = get_wiki_search_engine()

    filter_options = {
        "branches": ["All"] + sorted(base_df["branch"].dropna().unique().tolist()),
        "college_tiers": ["All"] + sorted(base_df["college_tier"].dropna().unique().tolist()),
        "placement_statuses": ["All", "Placed", "Not Placed"],
        "target_roles": sorted(base_df["target_role"].dropna().unique().tolist()),
        "columns": list(base_df.columns),
        "numeric_columns": base_df.select_dtypes(include=["number"]).columns.tolist(),
    }

    if fdf.empty:
        return {
            "kpis": {
                "total_students": 0,
                "placed_students": 0,
                "placement_rate_pct": 0.0,
                "avg_cgpa": 0.0,
                "avg_coding_score": 0.0,
                "avg_salary_lpa": 0.0,
                "classifier_accuracy_pct": round(float(ml_summary["classifier_test_accuracy"]) * 100.0, 2),
                "salary_r2": ml_summary["salary_test_r2"],
                "dsa_indexed_students": len(student_eng.index.doc_lengths),
                "dsa_student_terms": len(student_eng.index.index),
                "dsa_wiki_docs": len(wiki_eng.index.doc_lengths),
                "dsa_wiki_terms": len(wiki_eng.index.index),
            },
            "charts": {
                "by_branch": [],
                "by_college_tier": [],
                "company_mix": [],
                "job_roles": [],
                "assessment_averages": [],
                "salary_histogram": [],
                "by_cohort_year": [],
                "skills_summary": [],
            },
            "top_companies": [],
            "ml_summary": ml_summary,
            "filter_options": filter_options,
        }

    ext = compute_all_extended_analytics(fdf)
    k = ext["kpis"]
    role_counts = (
        fdf.groupby("target_role")
        .agg(total=("student_id", "count"), placed=("placement_status", lambda s: int((s == "Placed").sum())))
        .reset_index()
        .sort_values("total", ascending=True)
    )

    return {
        "kpis": {
            "total_students": k["total_students"],
            "placed_students": k["placed_students"],
            "not_placed_students": k["not_placed_students"],
            "placement_rate_pct": k["placement_rate_pct"],
            "avg_cgpa": k["avg_cgpa"],
            "avg_coding_score": k["avg_coding_score"],
            "avg_salary_lpa": k["avg_salary_lpa"],
            "median_salary_lpa": k["median_salary_lpa"],
            "classifier_accuracy_pct": round(float(ml_summary["classifier_test_accuracy"]) * 100.0, 2),
            "salary_r2": ml_summary["salary_test_r2"],
            "dsa_indexed_students": len(student_eng.index.doc_lengths),
            "dsa_student_terms": len(student_eng.index.index),
            "dsa_wiki_docs": len(wiki_eng.index.doc_lengths),
            "dsa_wiki_terms": len(wiki_eng.index.index),
        },
        "charts": {
            "by_branch": df_to_json_records(ext["by_branch"]),
            "by_college_tier": df_to_json_records(ext["by_college_tier"]),
            "company_mix": df_to_json_records(ext["company_type"]),
            "job_roles": df_to_json_records(role_counts),
            "assessment_averages": _build_assessment_comparison(fdf),
            "salary_histogram": _build_salary_histogram(fdf),
            "by_cohort_year": df_to_json_records(ext["by_cohort_year"]),
            "skills_summary": df_to_json_records(ext["skills_summary"]),
        },
        "top_companies": df_to_json_records(ext["top_companies"]),
        "ml_summary": ml_summary,
        "filter_options": filter_options,
    }


def build_dynamic_chart_data(
    x_col: str,
    y_col: str | None,
    agg_func: str = "mean",
    branch: str = "All",
    college_tier: str = "All",
    placement_status: str = "All",
) -> dict[str, Any]:
    """Compute aggregated Recharts-ready data for the Custom Dashboard Builder."""
    df = filter_dataframe(
        get_active_df(),
        branch=branch,
        college_tier=college_tier,
        placement_status=placement_status,
    )
    if df.empty or x_col not in df.columns:
        return {"x_key": x_col, "y_key": "value", "data": []}

    if not y_col or y_col not in df.columns or not pd.api.types.is_numeric_dtype(df[y_col]) or agg_func == "count":
        agg = df.groupby(x_col, dropna=False).size().reset_index(name="value")
        y_label = f"Count of {x_col}"
    else:
        agg = getattr(df.groupby(x_col, dropna=False)[y_col], agg_func)().reset_index(name="value")
        agg["value"] = agg["value"].round(2)
        y_label = f"{agg_func.title()}({y_col})"

    agg = agg.rename(columns={x_col: "name"})
    agg["name"] = agg["name"].astype(str)
    return {
        "x_key": "name",
        "y_key": "value",
        "y_label": y_label,
        "data": df_to_json_records(agg),
    }
