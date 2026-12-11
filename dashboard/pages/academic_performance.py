"""
Page 4: Academic Performance & Employability Score Analysis.
"""

from __future__ import annotations

import streamlit as st

from dashboard.components.charts import (
    build_academic_distribution_chart,
    build_academic_means_bar_chart,
    build_correlation_heatmap,
)
from dashboard.components.data_loader import DashboardDataContext
from dashboard.components.theme import render_page_header
from src.analytics.eda import (
    FEATURE_LABELS,
    compute_statistical_comparisons,
    get_correlation_matrix,
    get_numerical_distributions_by_status,
)
from src.preprocessing.validation import NUMERICAL_FEATURES


def render(data_ctx: DashboardDataContext) -> None:
    """Render the Academic Performance page."""
    df = data_ctx.df
    render_page_header(
        title="Academic Performance & Employability Scores",
        subtitle="Inspect percentage score distributions, correlations, and statistical differences between Placed and Not Placed students.",
        badge="Academic Performance",
    )

    st.info(
        "Note: The Kaggle Campus Recruitment dataset records academic scores as **percentage marks** "
        "(`ssc_p`, `hsc_p`, `degree_p`, `mba_p`) rather than CGPA, and `etest_p` represents an "
        "employability test score rather than a direct technical skills inventory."
    )

    selected_score = st.selectbox(
        "Select Score to Inspect",
        options=NUMERICAL_FEATURES,
        format_func=lambda k: FEATURE_LABELS.get(k, k),
    )

    st.plotly_chart(
        build_academic_distribution_chart(df, selected_score),
        use_container_width=True,
    )

    st.plotly_chart(build_academic_means_bar_chart(df), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            build_correlation_heatmap(
                get_correlation_matrix(df, include_salary_for_placed=False),
                "All Students (n = 215): Score Correlations",
            ),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            build_correlation_heatmap(
                get_correlation_matrix(df, include_salary_for_placed=True),
                "Placed Students Only (n = 148): Scores & Salary",
            ),
            use_container_width=True,
        )

    st.subheader("Group Summary by Placement Status")
    st.dataframe(
        get_numerical_distributions_by_status(df),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Statistical Group Comparisons (Non-Causal)")
    stat_tests = compute_statistical_comparisons(df)["numerical_tests"]
    st.dataframe(stat_tests, use_container_width=True, hide_index=True)
    st.caption(
        "Prior academic scores (`ssc_p`, `hsc_p`, `degree_p`) show strong observational separation "
        "between Placed and Not Placed groups (Cohen's d > 1.17), whereas `mba_p` shows minimal separation. "
        "Statistical tests measure association only and do not establish causation."
    )
