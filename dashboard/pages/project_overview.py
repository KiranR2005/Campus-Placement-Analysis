"""
Page 1: Project Overview for Campus Placement Data Analytics dashboard.
"""

from __future__ import annotations

import streamlit as st

from dashboard.components.charts import build_placement_donut_chart
from dashboard.components.data_loader import DashboardDataContext, compute_overview_kpis
from dashboard.components.theme import render_kpi_card, render_page_header
from src.analytics.eda import get_placement_distribution


def render(data_ctx: DashboardDataContext) -> None:
    """Render the Project Overview page."""
    df = data_ctx.df
    kpis = compute_overview_kpis(df)

    render_page_header(
        title="Campus Placement Data Analytics",
        subtitle=(
            "Exploratory analytics, SQL insights, and machine learning placement prediction "
            "built on the Kaggle Campus Recruitment dataset."
        ),
        badge="Project 1 • Overview",
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Students", f"{kpis['total_students']}", "Cleaned cohort records")
    with c2:
        render_kpi_card(
            "Placed Students",
            f"{kpis['placed_students']}",
            "Secured campus placement",
            variant="placed",
        )
    with c3:
        render_kpi_card(
            "Not Placed Students",
            f"{kpis['not_placed_students']}",
            "Salary preserved as NaN",
            variant="not-placed",
        )
    with c4:
        render_kpi_card(
            "Overall Placement Rate",
            f"{kpis['placement_percentage']:.2f}%",
            f"{kpis['placed_students']} / {kpis['total_students']} students",
            variant="accent",
        )

    st.markdown("---")
    left_col, right_col = st.columns([1.05, 1.15])

    with left_col:
        dist_df = get_placement_distribution(df)
        st.plotly_chart(build_placement_donut_chart(dist_df), use_container_width=True)
        st.caption(
            f"Active data source: **{data_ctx.data_source}** | "
            f"MySQL status: {'Connected' if data_ctx.mysql_available else 'Unavailable (using CSV fallback)'}"
        )

    with right_col:
        st.subheader("Project Objectives")
        st.markdown(
            """
            1. **Identify Placement Drivers:** Examine how prior academic percentages (`ssc_p`, `hsc_p`, `degree_p`, `mba_p`), employability test scores (`etest_p`), work experience (`workex`), and academic specialisation/degree type associate with placement and salary.
            2. **Leak-Free ML Prediction:** Compare Logistic Regression, Decision Tree, and Random Forest using stratified splits and cross-validation while excluding `salary` and `sl_no`.
            3. **Database & Interactive Reporting:** Provide reusable MySQL analytics alongside CSV-backed interactive exploration.
            """
        )

        st.subheader("Dataset Facts & Guardrails")
        st.info(
            "• **215** records (**148** Placed, **67** Not Placed), **14** analytical columns.\n"
            "• Academic scores are **percentage grades** (not CGPA).\n"
            "• `workex` reflects prior **work experience** (not specifically internships).\n"
            "• `etest_p` is an **employability test score** (not a direct technical skills list).\n"
            "• `salary` is missing (`NaN`) for all 67 `Not Placed` students and never imputed with `0`."
        )

    st.subheader("Technology Stack")
    t1, t2, t3, t4 = st.columns(4)
    t1.markdown("**Data & Numerics**\n- Python 3.12\n- Pandas & NumPy\n- SciPy")
    t2.markdown("**Database**\n- MySQL (`campus_placement_db`)\n- `mysql-connector-python`\n- `.env` config")
    t3.markdown("**Machine Learning**\n- Scikit-learn Pipelines\n- Logistic Regression\n- Decision Tree & Random Forest")
    t4.markdown("**Visualization & UI**\n- Streamlit\n- Plotly\n- Matplotlib & Seaborn")
