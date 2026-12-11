"""
Interactive Plotly chart builders for the Campus Placement Analytics dashboard.

Reuses precomputed analytical DataFrames from src/analytics/eda.py and
models/model_metadata.json so visual outputs remain strictly consistent with
the verified EDA and ML reports.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard.components.theme import PALETTE
from src.analytics.eda import FEATURE_LABELS, STATUS_ORDER, get_placement_rate_by_category
from src.preprocessing.validation import NUMERICAL_FEATURES, SALARY_COLUMN, TARGET_COLUMN


COLOR_MAP = {
    "Placed": PALETTE["placed"],
    "Not Placed": PALETTE["not_placed"],
}


def build_placement_donut_chart(dist_df: pd.DataFrame) -> go.Figure:
    """Create an interactive donut chart of overall placement outcomes."""
    fig = px.pie(
        dist_df,
        names="status",
        values="count",
        color="status",
        color_discrete_map=COLOR_MAP,
        hole=0.52,
        title="Placement Status Share",
    )
    fig.update_traces(
        textposition="inside",
        textinfo="label+value+percent",
        hovertemplate="<b>%{label}</b><br>Students: %{value}<br>Share: %{percent}<extra></extra>",
    )
    fig.update_layout(margin=dict(t=50, b=20, l=20, r=20), legend_title_text="Status")
    return fig


def build_categorical_placement_chart(
    df: pd.DataFrame,
    category_col: str,
    title: str,
) -> go.Figure:
    """Create a 2-panel interactive chart showing counts and placement % by category."""
    rate_df = get_placement_rate_by_category(df, category_col)
    label = FEATURE_LABELS.get(category_col, category_col)
    order = rate_df[category_col].astype(str).tolist()

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(f"Student Counts by {label}", f"Placement Rate (%) by {label}"),
        horizontal_spacing=0.12,
    )

    for status in STATUS_ORDER:
        col_key = "placed" if status == "Placed" else "not_placed"
        fig.add_trace(
            go.Bar(
                name=status,
                x=rate_df[category_col].astype(str),
                y=rate_df[col_key],
                marker_color=COLOR_MAP[status],
                text=rate_df[col_key],
                textposition="auto",
                hovertemplate=f"<b>%{{x}}</b><br>{status}: %{{y}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Bar(
            name="Placement %",
            x=rate_df[category_col].astype(str),
            y=rate_df["placement_percentage"],
            marker_color=PALETTE["accent"],
            text=[f"{v:.1f}%" for v in rate_df["placement_percentage"]],
            textposition="outside",
            showlegend=False,
            customdata=rate_df["total_students"],
            hovertemplate=(
                "<b>%{x}</b><br>Placement Rate: %{y:.2f}%<br>"
                "Total Students: %{customdata}<extra></extra>"
            ),
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        title_text=title,
        barmode="group",
        height=420,
        margin=dict(t=70, b=40, l=40, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1),
    )
    fig.update_xaxes(categoryorder="array", categoryarray=order)
    fig.update_yaxes(title_text="Students", row=1, col=1)
    fig.update_yaxes(title_text="Placement Rate (%)", range=[0, 115], row=1, col=2)
    return fig


def build_academic_distribution_chart(df: pd.DataFrame, score_col: str) -> go.Figure:
    """Create an interactive histogram + marginal boxplot for a score by status."""
    label = FEATURE_LABELS.get(score_col, score_col)
    fig = px.histogram(
        df,
        x=score_col,
        color=TARGET_COLUMN,
        category_orders={TARGET_COLUMN: STATUS_ORDER},
        color_discrete_map=COLOR_MAP,
        barmode="overlay",
        marginal="box",
        opacity=0.65,
        nbins=20,
        title=f"{label} Distribution by Placement Status",
        labels={score_col: label, TARGET_COLUMN: "Placement Status"},
    )
    fig.update_layout(height=440, margin=dict(t=60, b=40, l=40, r=20))
    return fig


def build_academic_means_bar_chart(df: pd.DataFrame) -> go.Figure:
    """Create a grouped bar chart comparing mean academic & employability scores."""
    metric_labels = {
        "ssc_p": "SSC %",
        "hsc_p": "HSC %",
        "degree_p": "Degree %",
        "etest_p": "Employability Test %",
        "mba_p": "MBA %",
    }
    avg_df = (
        df.groupby(TARGET_COLUMN)[NUMERICAL_FEATURES]
        .mean()
        .reindex(STATUS_ORDER)
        .reset_index()
        .melt(id_vars=TARGET_COLUMN, var_name="metric", value_name="mean_score")
    )
    avg_df["metric_label"] = avg_df["metric"].map(metric_labels)
    avg_df["mean_score"] = avg_df["mean_score"].round(2)

    fig = px.bar(
        avg_df,
        x="metric_label",
        y="mean_score",
        color=TARGET_COLUMN,
        barmode="group",
        text="mean_score",
        color_discrete_map=COLOR_MAP,
        title="Average Academic & Employability Scores by Placement Status",
        labels={"metric_label": "Assessment Stage", "mean_score": "Mean Score (%)"},
    )
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    fig.update_layout(yaxis_range=[0, 92], height=430, margin=dict(t=60, b=40, l=40, r=20))
    return fig


def build_correlation_heatmap(corr_df: pd.DataFrame, title: str) -> go.Figure:
    """Create an annotated interactive Plotly correlation heatmap."""
    fig = px.imshow(
        corr_df,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
        title=title,
    )
    fig.update_layout(height=430, margin=dict(t=60, b=40, l=40, r=20))
    return fig


def build_salary_histogram(placed_df: pd.DataFrame, salary_summary: dict) -> go.Figure:
    """Create an interactive salary histogram strictly for Placed students."""
    fig = px.histogram(
        placed_df,
        x=SALARY_COLUMN,
        nbins=18,
        marginal="box",
        color_discrete_sequence=[PALETTE["accent"]],
        title=f"Salary Distribution Among Placed Students (n = {len(placed_df)})",
        labels={SALARY_COLUMN: "Annual Salary (INR)"},
    )
    if "mean" in salary_summary:
        fig.add_vline(
            x=salary_summary["mean"],
            line_dash="dash",
            line_color=PALETTE["not_placed"],
            annotation_text=f"Mean: ₹{salary_summary['mean']:,.0f}",
            annotation_position="top right",
        )
    if "median" in salary_summary:
        fig.add_vline(
            x=salary_summary["median"],
            line_dash="solid",
            line_color=PALETTE["placed"],
            annotation_text=f"Median: ₹{salary_summary['median']:,.0f}",
            annotation_position="top left",
        )
    fig.update_layout(height=450, margin=dict(t=60, b=40, l=40, r=20))
    return fig


def build_salary_by_group_box(placed_df: pd.DataFrame, group_col: str) -> go.Figure:
    """Create an interactive salary boxplot by group strictly on Placed students."""
    label = FEATURE_LABELS.get(group_col, group_col)
    fig = px.box(
        placed_df,
        x=group_col,
        y=SALARY_COLUMN,
        color=group_col,
        points="all",
        title=f"Placed Salary Distribution by {label} (n = {len(placed_df)})",
        labels={group_col: label, SALARY_COLUMN: "Annual Salary (INR)"},
    )
    fig.update_layout(showlegend=False, height=430, margin=dict(t=60, b=40, l=40, r=20))
    return fig


def build_ml_metrics_chart(metrics_df: pd.DataFrame) -> go.Figure:
    """Create an interactive grouped bar chart comparing ML evaluation metrics."""
    melted = metrics_df.melt(
        id_vars="model_name",
        value_vars=[
            "cv_roc_auc_mean",
            "test_accuracy",
            "test_precision",
            "test_recall",
            "test_f1",
            "test_roc_auc",
        ],
        var_name="metric",
        value_name="score",
    )
    metric_names = {
        "cv_roc_auc_mean": "5-Fold CV ROC-AUC",
        "test_accuracy": "Test Accuracy",
        "test_precision": "Test Precision (Placed)",
        "test_recall": "Test Recall (Placed)",
        "test_f1": "Test F1 (Placed)",
        "test_roc_auc": "Test ROC-AUC",
    }
    melted["metric_label"] = melted["metric"].map(metric_names)

    fig = px.bar(
        melted,
        x="metric_label",
        y="score",
        color="model_name",
        barmode="group",
        text="score",
        title="Model Performance Comparison (Train 5-Fold CV & Hold-Out Test)",
        labels={"metric_label": "Metric", "score": "Score", "model_name": "Model"},
    )
    fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
    fig.update_layout(yaxis_range=[0, 1.15], height=460, margin=dict(t=60, b=40, l=40, r=20))
    return fig


def build_confusion_matrix_heatmap(cm: list[list[int]] | np.ndarray, model_name: str) -> go.Figure:
    """Create an interactive annotated confusion matrix heatmap."""
    labels = ["Not Placed", "Placed"]
    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="equal",
        title=f"{model_name} (n = 43)",
        labels={"x": "Predicted Label", "y": "Actual Label"},
    )
    fig.update_layout(
        coloraxis_showscale=False,
        height=320,
        margin=dict(t=50, b=40, l=40, r=20),
    )
    return fig
