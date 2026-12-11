"""
Extended Placement Analytics & EDA for the 21-attribute, 9,000-record dataset (Phase 5).

Preserves src/analytics/eda.py (215-row Kaggle EDA) completely intact while
providing branch, college-tier, CGPA, technical skill, communication,
internship, project, backlog, target-role, company, salary, and cohort-year
analytics for CampusPlacementAI.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def compute_extended_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core KPI metrics on the 21-column dataset."""
    total = int(len(df))
    placed_mask = df["placement_status"] == "Placed"
    placed_count = int(placed_mask.sum())
    not_placed_count = total - placed_count
    placed_salaries = df.loc[placed_mask, "salary_lpa"].dropna()

    return {
        "total_students": total,
        "placed_students": placed_count,
        "not_placed_students": not_placed_count,
        "placement_rate_pct": round((placed_count / total * 100.0), 2) if total else 0.0,
        "avg_cgpa": round(float(df["cgpa"].mean()), 2) if total else 0.0,
        "avg_coding_score": round(float(df["coding_score"].mean()), 2) if total else 0.0,
        "avg_salary_lpa": round(float(placed_salaries.mean()), 2) if not placed_salaries.empty else 0.0,
        "median_salary_lpa": round(float(placed_salaries.median()), 2) if not placed_salaries.empty else 0.0,
        "min_salary_lpa": round(float(placed_salaries.min()), 2) if not placed_salaries.empty else 0.0,
        "max_salary_lpa": round(float(placed_salaries.max()), 2) if not placed_salaries.empty else 0.0,
    }


def placement_rate_by_dimension(df: pd.DataFrame, dimension: str) -> pd.DataFrame:
    """Compute grouped student counts, placement rate, and placed mean salary."""
    if dimension not in df.columns:
        raise KeyError(f"Column {dimension!r} not in DataFrame.")

    grouped = (
        df.groupby(dimension, dropna=False)
        .agg(
            total_students=("student_id", "count"),
            placed_students=("placement_status", lambda s: int((s == "Placed").sum())),
            not_placed_students=("placement_status", lambda s: int((s == "Not Placed").sum())),
            avg_cgpa=("cgpa", "mean"),
            avg_salary_lpa=("salary_lpa", "mean"),
        )
        .reset_index()
    )
    grouped["placement_rate_pct"] = (
        grouped["placed_students"] / grouped["total_students"] * 100.0
    ).round(2)
    grouped["avg_cgpa"] = grouped["avg_cgpa"].round(2)
    grouped["avg_salary_lpa"] = grouped["avg_salary_lpa"].round(2)
    return grouped.sort_values("placement_rate_pct", ascending=False).reset_index(drop=True)


def analyze_technical_skills(df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Explode comma-separated technical skills to compute frequency, placement %, and avg salary."""
    if "skills" not in df.columns:
        return pd.DataFrame()

    temp = df[["student_id", "skills", "placement_status", "salary_lpa"]].copy()
    temp["skill"] = temp["skills"].fillna("").astype(str).str.split(",")
    exploded = temp.explode("skill")
    exploded["skill"] = exploded["skill"].str.strip()
    exploded = exploded[exploded["skill"] != ""]

    summary = (
        exploded.groupby("skill")
        .agg(
            student_count=("student_id", "count"),
            placed_count=("placement_status", lambda s: int((s == "Placed").sum())),
            avg_salary_lpa=("salary_lpa", "mean"),
        )
        .reset_index()
    )
    summary["placement_rate_pct"] = (
        summary["placed_count"] / summary["student_count"] * 100.0
    ).round(2)
    summary["avg_salary_lpa"] = summary["avg_salary_lpa"].round(2)
    return (
        summary.sort_values("student_count", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def analyze_assessment_averages_by_status(df: pd.DataFrame) -> pd.DataFrame:
    """Compare numerical academic & technical assessment means by placement_status."""
    cols = ["cgpa", "ssc_p", "hsc_p", "coding_score", "communication_score", "aptitude_score", "resume_score"]
    available = [c for c in cols if c in df.columns]
    grouped = df.groupby("placement_status")[available].mean().round(2).reset_index()
    return grouped


def analyze_company_hiring(df: pd.DataFrame, top_n: int = 12) -> dict[str, pd.DataFrame]:
    """Analyze placed-student company_type mix and top recruiting companies."""
    placed = df[df["placement_status"] == "Placed"].copy()
    if placed.empty:
        return {"company_type": pd.DataFrame(), "top_companies": pd.DataFrame()}

    by_type = (
        placed.groupby("company_type", dropna=True)
        .agg(hires=("student_id", "count"), avg_salary_lpa=("salary_lpa", "mean"))
        .reset_index()
    )
    by_type["share_pct"] = (by_type["hires"] / len(placed) * 100.0).round(2)
    by_type["avg_salary_lpa"] = by_type["avg_salary_lpa"].round(2)

    top_companies = (
        placed.groupby("company_name", dropna=True)
        .agg(
            hires=("student_id", "count"),
            avg_salary_lpa=("salary_lpa", "mean"),
            median_salary_lpa=("salary_lpa", "median"),
        )
        .reset_index()
        .sort_values("hires", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    top_companies["avg_salary_lpa"] = top_companies["avg_salary_lpa"].round(2)
    top_companies["median_salary_lpa"] = top_companies["median_salary_lpa"].round(2)
    return {"company_type": by_type, "top_companies": top_companies}


def compute_all_extended_analytics(df: pd.DataFrame) -> dict[str, Any]:
    """Bundle all Phase 5 analytics summaries for dashboard & AI tool consumption."""
    company_stats = analyze_company_hiring(df)
    return {
        "kpis": compute_extended_kpis(df),
        "by_branch": placement_rate_by_dimension(df, "branch"),
        "by_college_tier": placement_rate_by_dimension(df, "college_tier"),
        "by_internships": placement_rate_by_dimension(df, "internships"),
        "by_projects": placement_rate_by_dimension(df, "projects"),
        "by_backlogs": placement_rate_by_dimension(df, "backlogs"),
        "by_target_role": placement_rate_by_dimension(df, "target_role"),
        "by_cohort_year": placement_rate_by_dimension(df, "cohort_year").sort_values("cohort_year"),
        "skills_summary": analyze_technical_skills(df),
        "assessment_averages": analyze_assessment_averages_by_status(df),
        "company_type": company_stats["company_type"],
        "top_companies": company_stats["top_companies"],
    }
