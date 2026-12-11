"""
Model evaluation and comparison module for Project 1: Campus Placement Data Analytics.

Evaluates trained placement classification pipelines using 5-fold stratified
cross-validation on training data and hold-out test metrics, saves metadata, and
generates all 6 required ML evaluation visualizations in reports/figures/.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import plot_tree

from src.ml.train_models import (
    CLEANED_CSV_PATH,
    MODEL_DISPLAY_NAMES,
    MODELS_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    TEST_SIZE,
    TrainingArtifacts,
    build_model_pipeline,
    get_model_definitions,
    train_and_save_models,
)


FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
CLASS_LABELS = ["Not Placed", "Placed"]


@dataclass(frozen=True)
class EvaluationResult:
    """Structured container for cross-validation, test metrics, and figures."""

    comparison_df: pd.DataFrame
    cv_summary_df: pd.DataFrame
    confusion_matrices: dict[str, np.ndarray]
    classification_reports: dict[str, str]
    roc_curves: dict[str, dict[str, Any]]
    rf_feature_importance: pd.DataFrame
    best_model_key: str
    best_model_name: str
    figure_paths: list[Path]
    metadata_path: Path


def _compute_cross_validation_on_train(
    model_key: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> dict[str, float]:
    """
    Run stratified K-fold CV strictly on training data with an unfitted pipeline
    so StandardScaler and OneHotEncoder are fit inside each fold without leakage.
    """
    definitions = get_model_definitions(random_state=random_state)
    fresh_pipeline = build_model_pipeline(definitions[model_key]["estimator"])
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    scores = cross_validate(
        fresh_pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
            "roc_auc": "roc_auc",
        },
        return_train_score=False,
    )

    return {
        "cv_accuracy_mean": round(float(np.mean(scores["test_accuracy"])), 4),
        "cv_accuracy_std": round(float(np.std(scores["test_accuracy"], ddof=1)), 4),
        "cv_precision_mean": round(float(np.mean(scores["test_precision"])), 4),
        "cv_recall_mean": round(float(np.mean(scores["test_recall"])), 4),
        "cv_f1_mean": round(float(np.mean(scores["test_f1"])), 4),
        "cv_f1_std": round(float(np.std(scores["test_f1"], ddof=1)), 4),
        "cv_roc_auc_mean": round(float(np.mean(scores["test_roc_auc"])), 4),
        "cv_roc_auc_std": round(float(np.std(scores["test_roc_auc"], ddof=1)), 4),
    }


def _evaluate_single_pipeline(
    model_key: str,
    pipeline: Pipeline,
    artifacts: TrainingArtifacts,
) -> dict[str, Any]:
    """Compute train-fit, CV, and hold-out test metrics for a single pipeline."""
    y_train_pred = pipeline.predict(artifacts.X_train)
    y_test_pred = pipeline.predict(artifacts.X_test)

    train_acc = float(accuracy_score(artifacts.y_train, y_train_pred))
    test_acc = float(accuracy_score(artifacts.y_test, y_test_pred))
    test_prec = float(precision_score(artifacts.y_test, y_test_pred, pos_label=1, zero_division=0))
    test_rec = float(recall_score(artifacts.y_test, y_test_pred, pos_label=1, zero_division=0))
    test_f1 = float(f1_score(artifacts.y_test, y_test_pred, pos_label=1, zero_division=0))

    roc_auc: float | None = None
    roc_data: dict[str, Any] | None = None
    if hasattr(pipeline, "predict_proba"):
        y_test_prob = pipeline.predict_proba(artifacts.X_test)[:, 1]
        roc_auc = float(roc_auc_score(artifacts.y_test, y_test_prob))
        fpr, tpr, _ = roc_curve(artifacts.y_test, y_test_prob, pos_label=1)
        roc_data = {"fpr": fpr, "tpr": tpr, "auc": roc_auc}

    cm = confusion_matrix(artifacts.y_test, y_test_pred, labels=[0, 1])
    cls_report = classification_report(
        artifacts.y_test,
        y_test_pred,
        labels=[0, 1],
        target_names=CLASS_LABELS,
        digits=4,
        zero_division=0,
    )
    cv_metrics = _compute_cross_validation_on_train(
        model_key,
        artifacts.X_train,
        artifacts.y_train,
    )

    return {
        "model_key": model_key,
        "model_name": MODEL_DISPLAY_NAMES[model_key],
        "train_accuracy": round(train_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "test_precision": round(test_prec, 4),
        "test_recall": round(test_rec, 4),
        "test_f1": round(test_f1, 4),
        "test_roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "overfitting_gap": round(train_acc - test_acc, 4),
        "confusion_matrix": cm,
        "classification_report": cls_report,
        "roc_data": roc_data,
        "cv_metrics": cv_metrics,
    }


def _extract_rf_feature_importance(rf_pipeline: Pipeline) -> pd.DataFrame:
    """Extract and sort Random Forest feature importances mapped to encoded names."""
    preprocessor = rf_pipeline.named_steps["preprocessor"]
    classifier = rf_pipeline.named_steps["classifier"]
    feature_names = [
        name.replace("num__", "").replace("cat__", "")
        for name in preprocessor.get_feature_names_out()
    ]
    importances = classifier.feature_importances_
    return (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def _select_best_model(comparison_df: pd.DataFrame) -> str:
    """
    Select the best model primarily by 5-fold Stratified CV ROC-AUC, then CV F1,
    and finally hold-out test F1 to avoid selecting solely on the small test split.
    """
    ranked = comparison_df.sort_values(
        by=["cv_roc_auc_mean", "cv_f1_mean", "test_f1"],
        ascending=[False, False, False],
    )
    return str(ranked.iloc[0]["model_key"])


def _save_fig(fig: plt.Figure, output_path: Path) -> Path:
    """Save figure tightly and close it to prevent memory leaks."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_ml_visualizations(
    comparison_df: pd.DataFrame,
    confusion_matrices: dict[str, np.ndarray],
    roc_curves: dict[str, dict[str, Any]],
    rf_importance: pd.DataFrame,
    dt_pipeline: Pipeline,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate and save all 6 required ML evaluation visualizations."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["savefig.dpi"] = 180
    saved_paths: list[Path] = []

    # 1. Model accuracy comparison (CV Accuracy vs Test Accuracy)
    acc_melted = comparison_df.melt(
        id_vars="model_name",
        value_vars=["cv_accuracy_mean", "test_accuracy"],
        var_name="split",
        value_name="accuracy",
    )
    acc_melted["split"] = acc_melted["split"].map(
        {
            "cv_accuracy_mean": "5-Fold Train CV Accuracy",
            "test_accuracy": "Hold-Out Test Accuracy (n=43)",
        }
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(
        data=acc_melted,
        x="model_name",
        y="accuracy",
        hue="split",
        palette=["#4C78A8", "#2E8B57"],
        ax=ax,
    )
    ax.set_title("Model Accuracy Comparison (Train CV vs Hold-Out Test)")
    ax.set_xlabel("Classifier")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.12)
    ax.legend(title="Evaluation Split")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=9)
    saved_paths.append(_save_fig(fig, figures_dir / "14_ml_accuracy_comparison.png"))

    # 2. Precision, Recall, and F1 comparison (Test Set, positive class = Placed)
    prf_melted = comparison_df.melt(
        id_vars="model_name",
        value_vars=["test_precision", "test_recall", "test_f1"],
        var_name="metric",
        value_name="score",
    )
    prf_melted["metric"] = prf_melted["metric"].map(
        {
            "test_precision": "Precision (Placed)",
            "test_recall": "Recall (Placed)",
            "test_f1": "F1-Score (Placed)",
        }
    )
    fig, ax = plt.subplots(figsize=(9.5, 5))
    sns.barplot(
        data=prf_melted,
        x="model_name",
        y="score",
        hue="metric",
        palette="Set2",
        ax=ax,
    )
    ax.set_title("Hold-Out Test Precision, Recall, and F1-Score Comparison")
    ax.set_xlabel("Classifier")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.12)
    ax.legend(title="Metric")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=9)
    saved_paths.append(
        _save_fig(fig, figures_dir / "15_ml_precision_recall_f1_comparison.png")
    )

    # 3. Confusion matrix for each model
    fig, axes = plt.subplots(1, len(confusion_matrices), figsize=(15, 4.6))
    for ax, (key, cm) in zip(axes, confusion_matrices.items()):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=CLASS_LABELS,
            yticklabels=CLASS_LABELS,
            ax=ax,
        )
        ax.set_title(f"{MODEL_DISPLAY_NAMES[key]}")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")
    fig.suptitle(
        "Confusion Matrices on Hold-Out Test Set (n = 43)",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    saved_paths.append(_save_fig(fig, figures_dir / "16_ml_confusion_matrices.png"))

    # 4. ROC curves for all models
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for key, rdata in roc_curves.items():
        ax.plot(
            rdata["fpr"],
            rdata["tpr"],
            linewidth=2.0,
            label=f"{MODEL_DISPLAY_NAMES[key]} (AUC = {rdata['auc']:.3f})",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Chance (AUC = 0.500)")
    ax.set_title("ROC Curves on Hold-Out Test Set (Positive Class = Placed)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.03)
    ax.legend(loc="lower right")
    saved_paths.append(_save_fig(fig, figures_dir / "17_ml_roc_curves.png"))

    # 5. Random Forest feature importance
    top_rf = rf_importance.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 6))
    bars = ax.barh(top_rf["feature"], top_rf["importance"], color="#2B6CB0")
    ax.set_title("Random Forest Feature Importances (Top 15 Encoded Features)")
    ax.set_xlabel("Mean Decrease in Impurity (Gini Importance)")
    ax.set_ylabel("Feature")
    ax.set_xlim(0, max(top_rf["importance"]) * 1.18)
    for bar in bars:
        width = bar.get_width()
        ax.text(
            width + 0.003,
            bar.get_y() + bar.get_height() / 2.0,
            f"{width:.3f}",
            va="center",
            fontsize=8.5,
        )
    saved_paths.append(
        _save_fig(fig, figures_dir / "18_ml_random_forest_feature_importance.png")
    )

    # 6. Decision Tree visualization
    dt_preprocessor = dt_pipeline.named_steps["preprocessor"]
    dt_classifier = dt_pipeline.named_steps["classifier"]
    dt_feature_names = [
        name.replace("num__", "").replace("cat__", "")
        for name in dt_preprocessor.get_feature_names_out()
    ]
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(
        dt_classifier,
        feature_names=dt_feature_names,
        class_names=CLASS_LABELS,
        filled=True,
        rounded=True,
        fontsize=9,
        proportion=False,
        ax=ax,
    )
    ax.set_title(
        "Trained Decision Tree Structure (max_depth = 4, min_samples_leaf = 5)",
        fontsize=14,
    )
    saved_paths.append(
        _save_fig(fig, figures_dir / "19_ml_decision_tree_visualization.png")
    )

    return saved_paths


def evaluate_all_models(
    artifacts: TrainingArtifacts | None = None,
    csv_path: Path = CLEANED_CSV_PATH,
    models_dir: Path = MODELS_DIR,
    figures_dir: Path = FIGURES_DIR,
    metadata_path: Path = METADATA_PATH,
) -> EvaluationResult:
    """Evaluate all three placement models, save metadata, and generate plots."""
    art = (
        artifacts
        if artifacts is not None
        else train_and_save_models(
            csv_path=csv_path,
            models_dir=models_dir,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
        )
    )

    comparison_rows: list[dict[str, Any]] = []
    cv_rows: list[dict[str, Any]] = []
    confusion_matrices: dict[str, np.ndarray] = {}
    classification_reports: dict[str, str] = {}
    roc_curves: dict[str, dict[str, Any]] = {}

    for key, pipeline in art.pipelines.items():
        res = _evaluate_single_pipeline(key, pipeline, art)
        cv = res["cv_metrics"]
        comparison_rows.append(
            {
                "model_key": res["model_key"],
                "model_name": res["model_name"],
                "train_accuracy": res["train_accuracy"],
                "cv_accuracy_mean": cv["cv_accuracy_mean"],
                "cv_f1_mean": cv["cv_f1_mean"],
                "cv_roc_auc_mean": cv["cv_roc_auc_mean"],
                "test_accuracy": res["test_accuracy"],
                "test_precision": res["test_precision"],
                "test_recall": res["test_recall"],
                "test_f1": res["test_f1"],
                "test_roc_auc": res["test_roc_auc"],
                "overfitting_gap": res["overfitting_gap"],
            }
        )
        cv_rows.append({"model_key": key, "model_name": res["model_name"], **cv})
        confusion_matrices[key] = res["confusion_matrix"]
        classification_reports[key] = res["classification_report"]
        if res["roc_data"] is not None:
            roc_curves[key] = res["roc_data"]

    comparison_df = pd.DataFrame(comparison_rows)
    cv_summary_df = pd.DataFrame(cv_rows)
    rf_importance = _extract_rf_feature_importance(art.pipelines["random_forest"])
    best_key = _select_best_model(comparison_df)
    best_name = MODEL_DISPLAY_NAMES[best_key]

    figure_paths = generate_ml_visualizations(
        comparison_df=comparison_df,
        confusion_matrices=confusion_matrices,
        roc_curves=roc_curves,
        rf_importance=rf_importance,
        dt_pipeline=art.pipelines["decision_tree"],
        figures_dir=figures_dir,
    )

    metadata_payload = {
        "best_model_key": best_key,
        "best_model_name": best_name,
        "selection_criterion": "Highest 5-fold Stratified CV ROC-AUC on training split (tie-break: CV F1, Test F1)",
        "train_size": int(len(art.X_train)),
        "test_size": int(len(art.X_test)),
        "random_state": RANDOM_STATE,
        "features": art.X_train.columns.tolist(),
        "excluded_features": ["sl_no", "salary"],
        "class_labels": CLASS_LABELS,
        "model_files": {k: p.name for k, p in art.model_paths.items()},
        "model_configs": art.model_configs,
        "metrics": comparison_df.to_dict(orient="records"),
        "cv_summary": cv_summary_df.to_dict(orient="records"),
        "confusion_matrices": {k: cm.tolist() for k, cm in confusion_matrices.items()},
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    return EvaluationResult(
        comparison_df=comparison_df,
        cv_summary_df=cv_summary_df,
        confusion_matrices=confusion_matrices,
        classification_reports=classification_reports,
        roc_curves=roc_curves,
        rf_feature_importance=rf_importance,
        best_model_key=best_key,
        best_model_name=best_name,
        figure_paths=figure_paths,
        metadata_path=metadata_path,
    )


def main() -> None:
    """CLI entry point for training, evaluating, and plotting all three models."""
    result = evaluate_all_models()
    print("=" * 76)
    print("MACHINE LEARNING MODEL EVALUATION SUMMARY")
    print("=" * 76)
    print("\n--- Model Comparison Table ---")
    print(result.comparison_df.to_string(index=False))

    print("\n--- 5-Fold Stratified Cross-Validation (Training Split Only) ---")
    print(result.cv_summary_df.to_string(index=False))

    print("\n--- Confusion Matrices (rows=Actual [Not Placed, Placed], cols=Predicted) ---")
    for key, cm in result.confusion_matrices.items():
        print(f"\n[{MODEL_DISPLAY_NAMES[key]}]")
        print(cm)

    print("\n--- Classification Reports (Hold-Out Test Set) ---")
    for key, rep in result.classification_reports.items():
        print(f"\n[{MODEL_DISPLAY_NAMES[key]}]")
        print(rep)

    print("\n--- Top 10 Random Forest Feature Importances ---")
    print(result.rf_feature_importance.head(10).to_string(index=False))

    print(f"\nSelected Best Model: {result.best_model_name} ({result.best_model_key})")
    print(f"Metadata saved: {result.metadata_path}")
    print(f"Generated {len(result.figure_paths)} ML figures:")
    for p in result.figure_paths:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
