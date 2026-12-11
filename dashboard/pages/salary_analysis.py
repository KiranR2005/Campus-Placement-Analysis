"""
Page 6: Salary Analysis (Placed Students Only).
"""

from __future__ import annotations

import streamlit as st

from dashboard.components.charts import build_salary_by_group_box, build_salary_histogram
from dashboard.components.data_loader import DashboardDataContext
from dashboard.components.theme import render_kpi_card, render_page_header
from src.analytics.eda import FEATURE_LABELS, get_salary_analysis_placed


def render(data_ctx: DashboardDataContext) -> None:
    """Render the Salary Analysis page strictly for Placed students."""
    df = data_ctx.df
    placed_df = df[df["status"] == "Placed"].copy()
    salary_data = get_salary_analysis_placed(df)
    summary = salary_data["summary"]

    render_page_header(
        title="Salary Analysis (Placed Students Only)",
        subtitle="Compensation summary and group distributions calculated strictly on Placed graduates.",
        badge="Compensation Analytics",
    )

    st.info(
        f"Data Integrity Rule: Salary analysis includes only the **{summary['placed_count']} Placed** "
        f"students. All **{summary['excluded_not_placed_count']} Not Placed** records have `NaN` salary "
        "and are strictly excluded (never replaced with zero)."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Average Salary",
            f"₹{summary['mean']:,.0f}",
            f"Std Dev: ₹{summary['std']:,.0f}",
            variant="accent",
        )
    with c2:
        render_kpi_card(
            "Median Salary",
            f"₹{summary['median']:,.0f}",
            f"IQR: ₹{summary['iqr']:,.0f}",
            variant="placed",
        )
    with c3:
        render_kpi_card(
            "Minimum Salary",
            f"₹{summary['min']:,.0f}",
            f"25th percentile: ₹{summary['q25']:,.0f}",
        )
    with c4:
        render_kpi_card(
            "Maximum Salary",
            f"₹{summary['max']:,.0f}",
            f"75th percentile: ₹{summary['q75']:,.0f}",
            variant="not-placed",
        )

    st.markdown("---")
    st.plotly_chart(
        build_salary_histogram(placed_df, summary),
        use_container_width=True,
    )
    st.caption(
        f"Skewness = {summary['skewness']:.2f}: the distribution is strongly right-skewed due to "
        "a small number of high compensation offers up to ₹940,000, making median (₹265,000) "
        "more representative of a typical offer than mean (₹288,655)."
    )

    group_col = st.selectbox(
        "Compare Placed Salaries By",
        options=["specialisation", "degree_t", "workex", "gender"],
        format_func=lambda k: FEATURE_LABELS.get(k, k),
    )

    col1, col2 = st.columns([1.25, 0.95])
    with col1:
        st.plotly_chart(
            build_salary_by_group_box(placed_df, group_col),
            use_container_width=True,
        )
    with col2:
        st.subheader(f"Salary Summary by {FEATURE_LABELS.get(group_col, group_col)}")
        st.dataframe(
            salary_data["breakdowns"][group_col],
            use_container_width=True,
            hide_index=True,
        )
