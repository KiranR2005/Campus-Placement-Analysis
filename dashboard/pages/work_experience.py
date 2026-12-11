"""
Page 5: Work Experience Analysis.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components.charts import (
    build_categorical_placement_chart,
    build_salary_by_group_box,
)
from dashboard.components.data_loader import DashboardDataContext
from dashboard.components.theme import render_kpi_card, render_page_header
from src.analytics.eda import (
    compute_statistical_comparisons,
    get_placement_rate_by_category,
    get_salary_analysis_placed,
)


def render(data_ctx: DashboardDataContext) -> None:
    """Render the Work Experience Analysis page."""
    df = data_ctx.df
    render_page_header(
        title="Work Experience Analysis",
        subtitle="Examine how prior work experience (`workex`) relates to placement rates and post-placement salary.",
        badge="Work Experience",
    )

    st.info(
        "Note: `workex` records prior **work experience** (`Yes` / `No`), not specifically "
        "academic internship duration or count."
    )

    rate_df = get_placement_rate_by_category(df, "workex").set_index("workex")
    yes_rate = float(rate_df.loc["Yes", "placement_percentage"])
    no_rate = float(rate_df.loc["No", "placement_percentage"])
    yes_cnt = int(rate_df.loc["Yes", "total_students"])
    no_cnt = int(rate_df.loc["No", "total_students"])

    cat_tests = compute_statistical_comparisons(df)["categorical_tests"]
    workex_test = cat_tests.loc[cat_tests["feature"] == "workex"].iloc[0]

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card(
            "Placement Rate (workex = Yes)",
            f"{yes_rate:.2f}%",
            f"{int(rate_df.loc['Yes', 'placed'])} / {yes_cnt} students",
            variant="placed",
        )
    with c2:
        render_kpi_card(
            "Placement Rate (workex = No)",
            f"{no_rate:.2f}%",
            f"{int(rate_df.loc['No', 'placed'])} / {no_cnt} students",
            variant="not-placed",
        )
    with c3:
        render_kpi_card(
            "Chi-Square Test",
            f"p = {workex_test['p_value']:.6f}",
            f"χ² = {workex_test['chi2']:.2f} | Cramér's V = {workex_test['cramers_v']:.3f}",
            variant="accent",
        )

    st.markdown("---")
    st.plotly_chart(
        build_categorical_placement_chart(df, "workex", "Work Experience versus Placement"),
        use_container_width=True,
    )

    st.subheader("Cross-Breakdown: Work Experience by Specialisation & Degree Type")
    cross_df = (
        df.groupby(["workex", "specialisation"])["status"]
        .agg(
            total="count",
            placed=lambda s: int((s == "Placed").sum()),
            not_placed=lambda s: int((s == "Not Placed").sum()),
        )
        .reset_index()
    )
    cross_df["placement_rate_pct"] = (cross_df["placed"] / cross_df["total"] * 100.0).round(2)
    st.dataframe(cross_df, use_container_width=True, hide_index=True)

    placed_df = df[df["status"] == "Placed"].copy()
    salary_workex = get_salary_analysis_placed(df)["breakdowns"]["workex"]
    col1, col2 = st.columns([1.2, 0.9])
    with col1:
        st.plotly_chart(
            build_salary_by_group_box(placed_df, "workex"),
            use_container_width=True,
        )
    with col2:
        st.subheader("Placed Salary by Work Experience")
        st.dataframe(salary_workex, use_container_width=True, hide_index=True)
        st.caption("Salary comparisons strictly exclude the 67 Not Placed students.")
