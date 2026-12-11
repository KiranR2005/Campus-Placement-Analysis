"""
Unified Streamlit Entry Point for CampusPlacementAI (Phase 15).

Integrates all 16 sections across Project 1 (Campus Placement Analytics,
SQLite/SQL Lab, Data Management & Quality, Classification, Salary Regression,
Skill Gap, Custom Builder, Exports, HF AI Assistant, Agentic AI, Monitoring)
and Project 2 (Wikipedia Mini Search Engine & Student-Profile Search).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.components.theme import apply_dashboard_theme  # noqa: E402
from dashboard.pages.full_suite_pages import (  # noqa: E402
    render_agentic_workspace,
    render_ai_assistant,
    render_custom_dashboard_builder,
    render_data_quality,
    render_dataset_management,
    render_extended_analytics,
    render_extended_demographics,
    render_extended_ml_and_salary,
    render_overview,
    render_reports_and_exports,
    render_skill_gap,
    render_sql_lab,
    render_system_monitoring,
)
from database.repositories.student_repository import (  # noqa: E402
    get_active_students_df,
    seed_initial_synthetic_database,
)
from database.sqlite_connection import DEFAULT_SQLITE_DB_PATH, initialize_sqlite_database  # noqa: E402
from mini_search_engine.dashboard.app import (  # noqa: E402
    render_student_search_ui,
    render_wikipedia_search_ui,
)


NAV_SECTIONS = [
    "1. Project Overview",
    "2. Dataset Management",
    "3. Data Quality",
    "4. Placement Analytics",
    "5. Student Demographics",
    "6. Machine Learning",
    "7. Salary Prediction",
    "8. Skill Gap Analysis",
    "9. Wikipedia Mini Search Engine",
    "10. Student-Profile Search",
    "11. SQL Lab",
    "12. Custom Dashboard Builder",
    "13. Hugging Face AI Assistant",
    "14. Agentic AI Workspace",
    "15. Reports & Exports",
    "16. System Monitoring",
]


def _ensure_active_sqlite_dataframe() -> pd.DataFrame:
    """Load the active dataset from SQLite, initializing and seeding if absent."""
    if not DEFAULT_SQLITE_DB_PATH.exists():
        initialize_sqlite_database(DEFAULT_SQLITE_DB_PATH)
        seed_initial_synthetic_database(db_path=DEFAULT_SQLITE_DB_PATH)
    df = get_active_students_df(db_path=DEFAULT_SQLITE_DB_PATH)
    if df.empty:
        seed_initial_synthetic_database(db_path=DEFAULT_SQLITE_DB_PATH)
        df = get_active_students_df(db_path=DEFAULT_SQLITE_DB_PATH)
    return df


def run_unified_app() -> None:
    """Launch the unified 16-section CampusPlacementAI Streamlit application."""
    st.set_page_config(
        page_title="CampusPlacementAI — Full Suite",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_dashboard_theme()

    st.sidebar.title("CampusPlacementAI")
    st.sidebar.caption("Analytics • ML • Search • Agentic AI")
    section = st.sidebar.radio("Navigation", options=NAV_SECTIONS, index=0)

    df = _ensure_active_sqlite_dataframe()
    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"**Primary DB:** SQLite (`campus_placement.db`)\n\n"
        f"**Active Records:** {len(df):,} × {df.shape[1]}"
    )

    if section == "1. Project Overview":
        render_overview(df)
    elif section == "2. Dataset Management":
        render_dataset_management(df)
    elif section == "3. Data Quality":
        render_data_quality(df)
    elif section == "4. Placement Analytics":
        render_extended_analytics(df)
    elif section == "5. Student Demographics":
        render_extended_demographics(df)
    elif section == "6. Machine Learning":
        render_extended_ml_and_salary(mode="classification")
    elif section == "7. Salary Prediction":
        render_extended_ml_and_salary(mode="regression")
    elif section == "8. Skill Gap Analysis":
        render_skill_gap(df)
    elif section == "9. Wikipedia Mini Search Engine":
        render_wikipedia_search_ui()
    elif section == "10. Student-Profile Search":
        render_student_search_ui()
    elif section == "11. SQL Lab":
        render_sql_lab()
    elif section == "12. Custom Dashboard Builder":
        render_custom_dashboard_builder(df)
    elif section == "13. Hugging Face AI Assistant":
        render_ai_assistant()
    elif section == "14. Agentic AI Workspace":
        render_agentic_workspace()
    elif section == "15. Reports & Exports":
        render_reports_and_exports(df)
    elif section == "16. System Monitoring":
        render_system_monitoring()


if __name__ == "__main__":
    run_unified_app()
