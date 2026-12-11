"""
Page 9: About the Project & Architecture Overview.
"""

from __future__ import annotations

import streamlit as st

from dashboard.components.data_loader import DashboardDataContext
from dashboard.components.theme import render_page_header


def render(data_ctx: DashboardDataContext) -> None:
    """Render the About the Project page."""
    render_page_header(
        title="About the Project",
        subtitle="Architecture, methodology, data governance rules, and workspace roadmap.",
        badge="Documentation",
    )

    st.subheader("Project 1 Architecture — Campus Placement Data Analytics")
    st.markdown(
        """
        - **Preprocessing & Validation (`src/preprocessing/`):** Inspects raw data read-only, removes sequential identifier `sl_no`, preserves `NaN` salaries for `Not Placed` students, and isolates `StandardScaler` + `OneHotEncoder` inside train-only `ColumnTransformer` pipelines.
        - **MySQL Integration (`database/`, `src/database/`, `src/analytics/sql_analytics.py`):** Provides normalized schema (`campus_placement_db.student_placements`), `.env` credential loading, idempotent parameterized imports, and 16 analytical SQL queries, with graceful fallback to the cleaned CSV when MySQL is unavailable locally.
        - **Exploratory Data Analysis (`src/analytics/eda.py`, `reports/eda_analysis_report.md`):** Generates statistical comparisons and 13 figures across academic, demographic, work experience, and placed-only salary dimensions.
        - **Machine Learning (`src/ml/`):** Trains and compares Logistic Regression, Decision Tree, and Random Forest using 5-fold Stratified CV on the training split (`n = 172`) and hold-out test evaluation (`n = 43`), persisting complete pipelines via `joblib`.
        - **Interactive Dashboard (`dashboard/`):** Integrates verified data, charts, model comparisons, and live inference into one cohesive interface.
        """
    )

    st.subheader("Active Runtime Status")
    st.markdown(
        f"""
        - **Active Data Source:** `{data_ctx.data_source}`
        - **Loaded Rows × Columns:** `{data_ctx.df.shape[0]} × {data_ctx.df.shape[1]}`
        - **MySQL Availability:** `{"Connected" if data_ctx.mysql_available else "Unavailable"}`
        - **MySQL Diagnostic:** `{data_ctx.mysql_status_message}`
        """
    )

    st.subheader("Methodological Limitations")
    st.markdown(
        """
        1. **Observational Cohort (`n = 215`):** Statistical patterns and classifier outputs indicate associations within a small historical sample, not causal effects or guaranteed future hiring outcomes.
        2. **Feature Definitions:** `ssc_p`, `hsc_p`, `degree_p`, and `mba_p` represent percentages rather than CGPA; `workex` reflects prior work experience rather than internships specifically; `etest_p` captures employability test scores rather than specific technical skills.
        3. **Combined Workspace Scope:** This workspace is organized to host Project 1 (Campus Placement Data Analytics) alongside Project 2 (Mini Search Engine) as independent modules.
        """
    )
