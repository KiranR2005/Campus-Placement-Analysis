"""
Report generation (CSV / Excel / PDF exports), audit logs, and system monitoring endpoints.
"""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Response

from backend.app.dependencies.services import df_to_json_records, get_active_df
from backend.app.services.analytics_service import filter_dataframe, get_ml_summary_payload
from database.repositories.student_repository import log_audit_event
from src.analytics.extended_analytics import compute_all_extended_analytics
from src.exports.report_exporter import (
    export_dataframe_csv_bytes,
    export_report_excel_bytes,
    export_report_pdf_bytes,
)
from src.monitoring.system_monitor import (
    get_audit_logs,
    get_model_evaluation_history,
    get_system_health_snapshot,
)

router = APIRouter(prefix="/api", tags=["reports_monitoring"])


@router.get("/reports")
def list_available_reports() -> dict:
    """List downloadable report templates and dataset coverage."""
    df = get_active_df()
    ml = get_ml_summary_payload()
    return {
        "active_rows": int(len(df)),
        "formats": ["csv", "excel", "pdf"],
        "report_types": [
            {"id": "filtered_cohort", "name": "Filtered Student Cohort Report"},
            {"id": "branch_summary", "name": "Branch & Tier Placement Summary"},
            {"id": "ml_comparison", "name": "ML Classification & Salary Regression Summary"},
            {"id": "top_companies", "name": "Top Recruiting Companies Report"},
        ],
        "ml_summary": ml,
    }


@router.get("/reports/export/{fmt}")
def export_report(
    fmt: str,
    report_type: str = Query(default="filtered_cohort"),
    branch: str = Query(default="All"),
    college_tier: str = Query(default="All"),
    placement_status: str = Query(default="All"),
) -> Response:
    """Export filtered cohort analytics as genuine CSV, formatted Excel (.xlsx), or PDF bytes."""
    norm_fmt = fmt.lower().strip()
    if norm_fmt not in {"csv", "excel", "xlsx", "pdf"}:
        raise HTTPException(status_code=400, detail=f"Unsupported export format: {fmt!r}")

    fdf = filter_dataframe(
        get_active_df(),
        branch=branch,
        college_tier=college_tier,
        placement_status=placement_status,
    )
    ext = compute_all_extended_analytics(fdf) if not fdf.empty else {"kpis": {}, "by_branch": pd.DataFrame(), "top_companies": pd.DataFrame()}
    kpis = ext.get("kpis", {})
    applied = {"branch": branch, "college_tier": college_tier, "placement_status": placement_status, "report_type": report_type}

    if report_type == "branch_summary" and not ext["by_branch"].empty:
        target_df = ext["by_branch"]
        title = "Branch & Tier Placement Summary"
    elif report_type == "top_companies" and not ext["top_companies"].empty:
        target_df = ext["top_companies"]
        title = "Top Recruiting Companies Report"
    elif report_type == "ml_comparison":
        ml = get_ml_summary_payload()
        target_df = pd.DataFrame(ml.get("classifier_metrics", []))
        title = "ML Classification & Salary Regression Summary"
    else:
        target_df = fdf
        title = "Campus Placement Filtered Cohort Report"

    if norm_fmt == "csv":
        data = export_dataframe_csv_bytes(target_df)
        media_type = "text/csv; charset=utf-8"
        filename = f"{report_type}.csv"
    elif norm_fmt in {"excel", "xlsx"}:
        tables = {"Primary_Data": target_df}
        if not ext["by_branch"].empty:
            tables["Branch_Summary"] = ext["by_branch"]
        if not ext["top_companies"].empty:
            tables["Top_Companies"] = ext["top_companies"]
        data = export_report_excel_bytes(title, kpis, tables, applied_filters=applied)
        media_type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        filename = f"{report_type}.xlsx"
    else:
        chart_series = None
        if not ext["by_branch"].empty and "branch" in ext["by_branch"].columns and "placement_rate_pct" in ext["by_branch"].columns:
            chart_series = ext["by_branch"].set_index("branch")["placement_rate_pct"]
        data = export_report_pdf_bytes(
            title,
            kpis,
            table_df=target_df,
            applied_filters=applied,
            chart_series=chart_series,
            chart_title="Placement Rate (%) by Branch",
        )
        media_type = "application/pdf"
        filename = f"{report_type}.pdf"

    log_audit_event("export", f"export_{norm_fmt}", applied, status="SUCCESS")
    return Response(
        content=data,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/logs")
def read_audit_logs(
    category: str = Query(default="All"),
    limit: int = Query(default=150, ge=1, le=500),
) -> dict:
    """Return secret-redacted audit events from SQLite."""
    df = get_audit_logs(category=category, limit=limit)
    return {
        "count": int(len(df)),
        "logs": df_to_json_records(df),
    }


@router.get("/monitoring")
def read_monitoring_overview() -> dict:
    """Return comprehensive system health, model run history, and recent audit events."""
    health = get_system_health_snapshot()
    model_history = get_model_evaluation_history()
    recent_logs = get_audit_logs(limit=100)
    return {
        "health": health,
        "model_runs": df_to_json_records(model_history),
        "recent_logs": df_to_json_records(recent_logs),
    }
