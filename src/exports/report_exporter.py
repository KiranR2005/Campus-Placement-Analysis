"""
CSV, Excel (.xlsx), and PDF Report Generation & Export Engine (Phase 11).

Generates genuine downloadable reports from actual application DataFrames,
metrics, applied filters, and limitations using pandas, openpyxl, and
matplotlib.backends.backend_pdf.PdfPages.
"""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import openpyxl
from openpyxl.styles import Font, PatternFill
import pandas as pd


DEFAULT_LIMITATIONS = (
    "Analytics and model metrics reflect the active dataset in SQLite "
    "(the 9,000-row dataset is explicitly synthetic; the 215-row Kaggle dataset "
    "represents a small historical cohort). Predictions do not guarantee actual placement."
)


def export_dataframe_csv_bytes(df: pd.DataFrame) -> bytes:
    """Export any DataFrame to UTF-8 CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")


def export_report_excel_bytes(
    report_title: str,
    summary_metrics: dict[str, Any],
    tables: dict[str, pd.DataFrame],
    applied_filters: dict[str, Any] | None = None,
    limitations: str = DEFAULT_LIMITATIONS,
) -> bytes:
    """Create a multi-sheet formatted Excel (.xlsx) workbook in memory."""
    wb = openpyxl.Workbook()
    ws_summary = wb.active
    ws_summary.title = "Summary"

    header_fill = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)
    bold_font = Font(bold=True)

    ws_summary.append(["Report Title", report_title])
    ws_summary["A1"].font = bold_font
    ws_summary.append(["Generated At (UTC)", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")])
    ws_summary["A2"].font = bold_font
    ws_summary.append(["Applied Filters", str(applied_filters or "None")])
    ws_summary["A3"].font = bold_font
    ws_summary.append(["Limitations", limitations])
    ws_summary["A4"].font = bold_font
    ws_summary.append([])

    ws_summary.append(["Metric", "Value"])
    for cell in ws_summary[6]:
        cell.fill = header_fill
        cell.font = header_font

    for k, v in summary_metrics.items():
        ws_summary.append([str(k), v])

    ws_summary.column_dimensions["A"].width = 32
    ws_summary.column_dimensions["B"].width = 65

    for sheet_name, df in tables.items():
        safe_name = str(sheet_name)[:31].replace("/", "_").replace("\\", "_")
        ws = wb.create_sheet(title=safe_name)
        if df.empty:
            ws.append(["No records available for selected filters."])
            continue
        cols = [str(c) for c in df.columns]
        ws.append(cols)
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
        for row in df.head(5000).itertuples(index=False, name=None):
            cleaned_row = [None if pd.isna(val) else val for val in row]
            ws.append(cleaned_row)
        for idx, col_name in enumerate(cols, start=1):
            col_letter = openpyxl.utils.get_column_letter(idx)
            ws.column_dimensions[col_letter].width = max(14, min(32, len(col_name) + 6))

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def export_report_pdf_bytes(
    report_title: str,
    summary_metrics: dict[str, Any],
    table_df: pd.DataFrame | None = None,
    applied_filters: dict[str, Any] | None = None,
    limitations: str = DEFAULT_LIMITATIONS,
    chart_series: pd.Series | None = None,
    chart_title: str = "Summary Distribution",
) -> bytes:
    """Generate a formatted PDF report in memory using Matplotlib PdfPages."""
    buf = io.BytesIO()
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    with PdfPages(buf) as pdf:
        # Page 1: Title, Metadata, Summary Metrics, Limitations
        fig = plt.figure(figsize=(8.27, 11.69))
        ax = fig.add_axes([0.08, 0.08, 0.84, 0.84])
        ax.axis("off")

        ax.text(0.0, 0.96, "CampusPlacementAI — Official Report Export", fontsize=11, color="#2B6CB0", fontweight="bold")
        ax.text(0.0, 0.92, report_title, fontsize=17, color="#1E3A5F", fontweight="bold")
        ax.text(0.0, 0.88, f"Generated: {generated_at}", fontsize=9.5, color="#4A5568")
        ax.text(0.0, 0.85, f"Filters: {applied_filters or 'None'}", fontsize=9.5, color="#4A5568")

        ax.plot([0.0, 1.0], [0.83, 0.83], color="#CBD5E0", linewidth=1.2)
        ax.text(0.0, 0.79, "Summary Metrics", fontsize=12, color="#1E3A5F", fontweight="bold")

        y_pos = 0.75
        for k, v in list(summary_metrics.items())[:18]:
            ax.text(0.02, y_pos, f"{k}:", fontsize=10, fontweight="bold", color="#2D3748")
            ax.text(0.45, y_pos, f"{v}", fontsize=10, color="#1A202C")
            y_pos -= 0.032

        if chart_series is not None and not chart_series.empty:
            chart_ax = fig.add_axes([0.12, 0.17, 0.76, 0.24])
            chart_series.head(10).plot(kind="bar", ax=chart_ax, color="#2B6CB0")
            chart_ax.set_title(chart_title, fontsize=10.5, fontweight="bold")
            chart_ax.tick_params(axis="x", rotation=25, labelsize=8)
            chart_ax.tick_params(axis="y", labelsize=8)

        ax.text(0.0, 0.07, "Limitations & Scope Note:", fontsize=9.5, fontweight="bold", color="#744210")
        ax.text(0.0, 0.02, limitations, fontsize=8.5, color="#4A5568", wrap=True)
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: Data Table Preview (if provided)
        if table_df is not None and not table_df.empty:
            preview = table_df.head(22).copy()
            # Truncate wide text cells for clean PDF layout
            preview = preview.iloc[:, :8]
            for c in preview.columns:
                preview[c] = preview[c].astype(str).str.slice(0, 22)

            fig2 = plt.figure(figsize=(11.69, 8.27))
            ax2 = fig2.add_axes([0.04, 0.06, 0.92, 0.86])
            ax2.axis("off")
            ax2.set_title(f"{report_title} — Data Preview (Top {len(preview)} Rows)", fontsize=12, fontweight="bold")
            tbl = ax2.table(
                cellText=preview.values,
                colLabels=list(preview.columns),
                loc="center",
                cellLoc="left",
            )
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(8)
            tbl.scale(1.0, 1.35)
            pdf.savefig(fig2)
            plt.close(fig2)

    return buf.getvalue()
