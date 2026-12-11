"""
Main Streamlit entry point for Project 1: Campus Placement Data Analytics.

Provides unified 9-page sidebar navigation, optional MySQL/CSV data source
switching with graceful fallback, and reusable `run_placement_dashboard()`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components.data_loader import (
    DashboardDataContext,
    load_dashboard_data,
    load_model_metadata,
)
from dashboard.components.theme import apply_dashboard_theme
from dashboard.pages import (
    about_project,
    academic_performance,
    ml_comparison,
    placement_analytics,
    placement_prediction,
    project_overview,
    salary_analysis,
    student_demographics,
    work_experience,
)


PAGE_REGISTRY: dict[str, Callable[[DashboardDataContext], None]] = {
    "1. Project Overview": project_overview.render,
    "2. Placement Analytics": placement_analytics.render,
    "3. Student Demographics": student_demographics.render,
    "4. Academic Performance": academic_performance.render,
    "5. Work Experience Analysis": work_experience.render,
    "6. Salary Analysis": salary_analysis.render,
}


def run_placement_dashboard(configure_page: bool = True) -> None:
    """Render the complete Campus Placement Data Analytics Streamlit dashboard."""
    if configure_page:
        st.set_page_config(
            page_title="Campus Placement Data Analytics",
            page_icon="🎓",
            layout="wide",
            initial_sidebar_state="expanded",
        )

    apply_dashboard_theme()

    st.sidebar.title("Campus Placement Analytics")
    st.sidebar.caption("Project 1 • Data Analytics & ML")

    all_pages = [
        "1. Project Overview",
        "2. Placement Analytics",
        "3. Student Demographics",
        "4. Academic Performance",
        "5. Work Experience Analysis",
        "6. Salary Analysis",
        "7. Machine Learning Model Comparison",
        "8. Placement Prediction",
        "9. About the Project",
    ]
    selected_page = st.sidebar.radio("Navigation", options=all_pages, index=0)

    st.sidebar.markdown("---")
    prefer_mysql = st.sidebar.toggle(
        "Use MySQL if configured",
        value=False,
        help="Reads from campus_placement_db when .env, driver, and MySQL Server are ready; otherwise uses cleaned CSV.",
    )

    data_ctx = load_dashboard_data(prefer_mysql=prefer_mysql)
    st.sidebar.caption(
        f"**Source:** {'MySQL' if data_ctx.sql_results is not None else 'Cleaned CSV'}\n\n"
        f"**Records:** {len(data_ctx.df)} ({int((data_ctx.df['status'] == 'Placed').sum())} Placed, "
        f"{int((data_ctx.df['status'] == 'Not Placed').sum())} Not Placed)"
    )

    if selected_page in PAGE_REGISTRY:
        PAGE_REGISTRY[selected_page](data_ctx)
    elif selected_page == "7. Machine Learning Model Comparison":
        ml_comparison.render(load_model_metadata())
    elif selected_page == "8. Placement Prediction":
        placement_prediction.render(load_model_metadata())
    elif selected_page == "9. About the Project":
        about_project.render(data_ctx)


def main() -> None:
    """Standalone Streamlit entry point."""
    run_placement_dashboard(configure_page=True)


if __name__ == "__main__":
    main()
