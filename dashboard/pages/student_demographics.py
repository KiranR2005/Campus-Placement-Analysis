"""
Page 3: Student Demographics & Educational Background Analysis.
"""

from __future__ import annotations

import streamlit as st

from dashboard.components.charts import build_categorical_placement_chart
from dashboard.components.data_loader import DashboardDataContext
from dashboard.components.theme import render_page_header
from src.analytics.eda import get_placement_rate_by_category


DEMOGRAPHIC_COLUMNS = {
    "gender": "Gender",
    "ssc_b": "SSC (10th) Education Board",
    "hsc_b": "HSC (12th) Education Board",
    "hsc_s": "HSC (12th) Academic Stream",
    "degree_t": "Undergraduate Degree Type",
}


def render(data_ctx: DashboardDataContext) -> None:
    """Render the Student Demographics page."""
    df = data_ctx.df
    render_page_header(
        title="Student Demographics & Background",
        subtitle="Compare cohort representation and placement rates across gender, school boards, HSC streams, and undergraduate degree fields.",
        badge="Demographics",
    )

    selected_col = st.selectbox(
        "Choose Demographic / Background Dimension",
        options=list(DEMOGRAPHIC_COLUMNS.keys()),
        format_func=lambda k: DEMOGRAPHIC_COLUMNS[k],
    )

    st.plotly_chart(
        build_categorical_placement_chart(
            df,
            selected_col,
            f"{DEMOGRAPHIC_COLUMNS[selected_col]} vs Placement",
        ),
        use_container_width=True,
    )

    st.subheader(f"Placement Breakdown Table — {DEMOGRAPHIC_COLUMNS[selected_col]}")
    rate_df = get_placement_rate_by_category(df, selected_col)
    st.dataframe(rate_df, use_container_width=True, hide_index=True)

    st.subheader("All Demographic & Background Placement Rates")
    cols = st.columns(2)
    for idx, (col_name, label) in enumerate(DEMOGRAPHIC_COLUMNS.items()):
        with cols[idx % 2]:
            st.markdown(f"**{label}**")
            st.dataframe(
                get_placement_rate_by_category(df, col_name),
                use_container_width=True,
                hide_index=True,
            )

    st.caption(
        "Note: Subgroups such as `hsc_s = Arts` (n = 11) and `degree_t = Others` (n = 11) "
        "have small sample sizes; percentages in small subgroups should be interpreted cautiously."
    )
