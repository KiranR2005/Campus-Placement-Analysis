"""
Dashboard KPIs, placement analytics, salary analytics, companies, and custom chart endpoints.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from backend.app.dependencies.services import df_to_json_records, get_active_df
from backend.app.schemas.models import CustomChartRequest
from backend.app.services.analytics_service import (
    build_dynamic_chart_data,
    filter_dataframe,
    get_dashboard_summary,
)

router = APIRouter(prefix="/api/dashboard", tags=["dashboard"])


@router.get("/summary")
def read_dashboard_summary(
    branch: str = Query(default="All"),
    college_tier: str = Query(default="All"),
    placement_status: str = Query(default="All"),
) -> dict:
    """Return full KPIs, Recharts series, top companies, filter options, and ML summary."""
    return get_dashboard_summary(
        branch=branch,
        college_tier=college_tier,
        placement_status=placement_status,
    )


@router.get("/placement")
def read_placement_analytics(
    branch: str = Query(default="All"),
    college_tier: str = Query(default="All"),
    placement_status: str = Query(default="All"),
) -> dict:
    """Return placement-focused analytics breakdowns and skill cohort trends."""
    summary = get_dashboard_summary(
        branch=branch,
        college_tier=college_tier,
        placement_status=placement_status,
    )
    return {
        "kpis": summary["kpis"],
        "charts": summary["charts"],
        "filter_options": summary["filter_options"],
    }


@router.get("/salary")
def read_salary_analytics(
    branch: str = Query(default="All"),
    college_tier: str = Query(default="All"),
) -> dict:
    """Return placed-only salary statistics and LPA distribution (never coerces missing salaries to zero)."""
    summary = get_dashboard_summary(
        branch=branch,
        college_tier=college_tier,
        placement_status="All",
    )
    df = filter_dataframe(get_active_df(), branch=branch, college_tier=college_tier, placement_status="Placed")
    sal = df["salary_lpa"].dropna()
    stats = {
        "placed_count": int(len(df)),
        "salary_records": int(len(sal)),
        "mean_lpa": round(float(sal.mean()), 2) if not sal.empty else 0.0,
        "median_lpa": round(float(sal.median()), 2) if not sal.empty else 0.0,
        "min_lpa": round(float(sal.min()), 2) if not sal.empty else 0.0,
        "max_lpa": round(float(sal.max()), 2) if not sal.empty else 0.0,
        "p90_lpa": round(float(sal.quantile(0.90)), 2) if not sal.empty else 0.0,
    }
    tier_salary = []
    if not df.empty:
        grp = (
            df.dropna(subset=["salary_lpa"])
            .groupby("college_tier")["salary_lpa"]
            .agg(["count", "mean", "median", "max"])
            .reset_index()
        )
        grp[["mean", "median", "max"]] = grp[["mean", "median", "max"]].round(2)
        tier_salary = df_to_json_records(grp)
    return {
        "stats": stats,
        "salary_histogram": summary["charts"]["salary_histogram"],
        "by_college_tier": tier_salary,
        "by_company_type": summary["charts"]["company_mix"],
        "top_companies": summary["top_companies"],
    }


@router.get("/companies")
def read_top_companies(
    branch: str = Query(default="All"),
    college_tier: str = Query(default="All"),
    placement_status: str = Query(default="All"),
) -> dict:
    """Return top recruiting companies table and company-type mix."""
    summary = get_dashboard_summary(
        branch=branch,
        college_tier=college_tier,
        placement_status=placement_status,
    )
    return {
        "top_companies": summary["top_companies"],
        "company_mix": summary["charts"]["company_mix"],
    }


@router.post("/custom-chart")
def create_custom_chart(payload: CustomChartRequest) -> dict:
    """Generate dynamic Recharts series for the Custom Dashboard Builder."""
    df = get_active_df()
    if payload.x_col not in df.columns:
        raise HTTPException(status_code=400, detail=f"Unknown X-axis column: {payload.x_col}")
    if payload.y_col and payload.y_col not in df.columns:
        raise HTTPException(status_code=400, detail=f"Unknown Y-axis column: {payload.y_col}")
    result = build_dynamic_chart_data(
        x_col=payload.x_col,
        y_col=payload.y_col,
        agg_func=payload.agg_func,
        branch=payload.branch,
        college_tier=payload.college_tier,
        placement_status=payload.placement_status,
    )
    result["chart_type"] = payload.chart_type
    return result
