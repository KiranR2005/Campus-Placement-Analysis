"""
Page 7: Machine Learning Model Comparison.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard.components.charts import (
    build_confusion_matrix_heatmap,
    build_ml_metrics_chart,
)
from dashboard.components.data_loader import load_model_metadata
from dashboard.components.theme import render_kpi_card, render_page_header
from src.ml.evaluate_models import FIGURES_DIR


def render(metadata: dict | None = None) -> None:
    """Render the Machine Learning Model Comparison page using saved evaluation metadata."""
    meta = metadata if metadata is not None else load_model_metadata()
    metrics_df = pd.DataFrame(meta["metrics"])
    cv_df = pd.DataFrame(meta["cv_summary"])
    best_key = meta["best_model_key"]
    best_name = meta["best_model_name"]
    best_row = metrics_df.loc[metrics_df["model_key"] == best_key].iloc[0]
    rf_row = metrics_df.loc[metrics_df["model_key"] == "random_forest"].iloc[0]

    render_page_header(
        title="Machine Learning Model Comparison",
        subtitle=(
            f"Leak-free evaluation across {meta['train_size']} training samples (5-fold Stratified CV) "
            f"and {meta['test_size']} hold-out test samples (random_state = {meta['random_state']})."
        ),
        badge="Model Evaluation",
    )

    st.success(
        f"**Selected Default Model: {best_name}** — selected via 5-fold Stratified CV on the training split "
        f"(CV ROC-AUC = **{best_row['cv_roc_auc_mean']:.4f}**, CV F1 = **{best_row['cv_f1_mean']:.4f}**, "
        f"smallest train-to-test overfitting gap = **{best_row['overfitting_gap']:.4f}**). "
        f"**Random Forest** also performs strongly on the 43-sample hold-out test set "
        f"(Test Accuracy = **{rf_row['test_accuracy']:.4f}**, Test F1 = **{rf_row['test_f1']:.4f}**, "
        f"Test ROC-AUC = **{rf_row['test_roc_auc']:.4f}**), though with a larger train-fit gap "
        f"(**{rf_row['overfitting_gap']:.4f}**) and higher CV fold variance."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Default Model",
            best_name,
            "Selected on Train CV",
            variant="placed",
        )
    with c2:
        render_kpi_card(
            "Default CV ROC-AUC",
            f"{best_row['cv_roc_auc_mean']:.4f}",
            f"Test ROC-AUC: {best_row['test_roc_auc']:.4f}",
            variant="accent",
        )
    with c3:
        render_kpi_card(
            "Default Test Accuracy",
            f"{best_row['test_accuracy']:.4f}",
            f"Precision: {best_row['test_precision']:.4f} | Recall: {best_row['test_recall']:.4f}",
        )
    with c4:
        render_kpi_card(
            "Best Hold-Out Test Acc",
            f"{rf_row['test_accuracy']:.4f}",
            "Random Forest (n = 43 test)",
        )

    st.markdown("---")
    st.plotly_chart(build_ml_metrics_chart(metrics_df), use_container_width=True)

    st.subheader("Hold-Out Test & Overfitting Comparison (Positive Class = Placed)")
    display_cols = [
        "model_name",
        "train_accuracy",
        "cv_accuracy_mean",
        "cv_f1_mean",
        "cv_roc_auc_mean",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_roc_auc",
        "overfitting_gap",
    ]
    st.dataframe(metrics_df[display_cols], use_container_width=True, hide_index=True)

    st.subheader("5-Fold Stratified Cross-Validation Summary (Training Split Only, n = 172)")
    st.dataframe(cv_df, use_container_width=True, hide_index=True)

    st.subheader("Confusion Matrices (Hold-Out Test Split, n = 43)")
    cm_cols = st.columns(3)
    cms = meta["confusion_matrices"]
    for idx, row in metrics_df.iterrows():
        key = row["model_key"]
        with cm_cols[idx % 3]:
            st.plotly_chart(
                build_confusion_matrix_heatmap(cms[key], row["model_name"]),
                use_container_width=True,
            )

    st.subheader("Diagnostic Plots from Evaluation Pipeline")
    tab_roc, tab_imp, tab_tree = st.tabs(
        ["ROC Curves", "Random Forest Feature Importance", "Decision Tree Structure"]
    )
    with tab_roc:
        roc_path = Path(FIGURES_DIR) / "17_ml_roc_curves.png"
        if roc_path.exists():
            st.image(str(roc_path), use_column_width=True)
    with tab_imp:
        imp_path = Path(FIGURES_DIR) / "18_ml_random_forest_feature_importance.png"
        if imp_path.exists():
            st.image(str(imp_path), use_column_width=True)
    with tab_tree:
        tree_path = Path(FIGURES_DIR) / "19_ml_decision_tree_visualization.png"
        if tree_path.exists():
            st.image(str(tree_path), use_column_width=True)

    with st.expander("Saved Model Configurations & Leakage Guardrails"):
        st.json(
            {
                "features_used": meta["features"],
                "excluded_features": meta["excluded_features"],
                "model_configs": meta["model_configs"],
            }
        )
