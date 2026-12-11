"""
Page 2: Interactive Placement Analytics for Campus Placement Data Analytics.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.components.charts import (
    build_academic_means_bar_chart,
    build_categorical_placement_chart,
    build_placement_donut_chart,
)
from dashboard.components.data_loader import DashboardDataContext, compute_overview_kpis
from dashboard.components.theme import render_kpi_card, render_page_header
from src.analytics.eda import get_placement_distribution


def _apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Render interactive multi-select filters and return the filtered subset."""
    with st.expander("Filter Student Cohort", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        genders = f1.multiselect(
            "Gender",
            options=sorted(df["gender"].unique()),
            default=sorted(df["gender"].unique()),
        )
        degrees = f2.multiselect(
            "Degree Type",
            options=sorted(df["degree_t"].unique()),
            default=sorted(df["degree_t"].unique()),
        )
        specs = f3.multiselect(
            "MBA Specialisation",
            options=sorted(df["specialisation"].unique()),
            default=sorted(df["specialisation"].unique()),
        )
        workex_vals = f4.multiselect(
            "Work Experience",
            options=sorted(df["workex"].unique()),
            default=sorted(df["workex"].unique()),
        )

    filtered = df[
        df["gender"].isin(genders)
        & df["degree_t"].isin(degrees)
        & df["specialisation"].isin(specs)
        & df["workex"].isin(workex_vals)
    ].copy()
    return filtered


def render(data_ctx: DashboardDataContext) -> None:
    """Render the Placement Analytics page with interactive filters."""
    render_page_header(
        title="Placement Analytics",
        subtitle="Interactive breakdown of placement outcomes across demographics, academic branches, work experience, and academic scores.",
        badge="Exploratory Analytics",
    )

    filtered_df = _apply_filters(data_ctx.df)
    if filtered_df.empty:
        st.warning("No student records match the selected filters. Adjust filter selections above.")
        return

    kpis = compute_overview_kpis(filtered_df)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Filtered Students", f"{kpis['total_students']}")
    with c2:
        render_kpi_card("Placed", f"{kpis['placed_students']}", variant="placed")
    with c3:
        render_kpi_card("Not Placed", f"{kpis['not_placed_students']}", variant="not-placed")
    with c4:
        render_kpi_card("Placement Rate", f"{kpis['placement_percentage']:.2f}%", variant="accent")

    st.markdown("---")
    r1_col1, r1_col2 = st.columns([0.9, 1.3])
    with r1_col1:
        st.plotly_chart(
            build_placement_donut_chart(get_placement_distribution(filtered_df)),
            use_container_width=True,
        )
    with r1_col2:
        st.plotly_chart(
            build_academic_means_bar_chart(filtered_df),
            use_container_width=True,
        )

    st.plotly_chart(
        build_categorical_placement_chart(filtered_df, "gender", "Gender-wise Placement"),
        use_container_width=True,
    )
    st.plotly_chart(
        build_categorical_placement_chart(filtered_df, "degree_t", "Degree Type versus Placement"),
        use_container_width=True,
    )
    st.plotly_chart(
        build_categorical_placement_chart(
            filtered_df, "specialisation", "MBA Specialisation versus Placement"
        ),
        use_container_width=True,
    )
    st.plotly_chart(
        build_categorical_placement_chart(filtered_df, "workex", "Work Experience versus Placement"),
        use_container_width=True,
    )

    if data_ctx.sql_results:
        with st.expander("Live MySQL Query Results (16 Analytical Queries)"):
            selected_query = st.selectbox(
                "Select SQL Query",
                options=list(data_ctx.sql_results.keys()),
            )
            st.dataframe(data_ctx.sql_results[selected_query], use_container_width=True)
