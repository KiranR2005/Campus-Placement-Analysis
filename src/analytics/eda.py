"""
Exploratory Data Analysis (EDA) module for Project 1: Campus Placement Data Analytics.

Provides reusable functions for statistical summaries, missing-value checks,
categorical placement rates, placed-only salary analysis, statistical group
comparisons, and publication-quality Matplotlib/Seaborn visualizations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.preprocessing.validation import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    SALARY_COLUMN,
    TARGET_COLUMN,
    assert_valid_report,
    validate_cleaned_dataframe,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEANED_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_placement_data.csv"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

STATUS_ORDER = ["Placed", "Not Placed"]
STATUS_PALETTE = {"Placed": "#2E8B57", "Not Placed": "#D95F02"}

FEATURE_LABELS = {
    "ssc_p": "SSC (10th) Percentage (%)",
    "hsc_p": "HSC (12th) Percentage (%)",
    "degree_p": "Undergraduate Degree Percentage (%)",
    "etest_p": "Employability Test Score (%)",
    "mba_p": "MBA Percentage (%)",
    "gender": "Gender",
    "workex": "Prior Work Experience",
    "degree_t": "Undergraduate Degree Type",
    "specialisation": "MBA Specialisation",
    "ssc_b": "SSC Board",
    "hsc_b": "HSC Board",
    "hsc_s": "HSC Stream",
}


def load_cleaned_data(csv_path: Path = CLEANED_CSV_PATH) -> pd.DataFrame:
    """Load and validate the cleaned placement dataset read-only."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {csv_path}")
    df = pd.read_csv(csv_path)
    report = validate_cleaned_dataframe(df, expected_rows=len(df))
    assert_valid_report(report, stage="EDA cleaned dataset")
    return df


def get_dataset_overview(df: pd.DataFrame) -> dict[str, Any]:
    """Return structural overview metrics for the cleaned analytical dataset."""
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": df.columns.tolist(),
        "numerical_columns": [c for c in NUMERICAL_FEATURES + [SALARY_COLUMN] if c in df.columns],
        "categorical_columns": [c for c in CATEGORICAL_FEATURES + [TARGET_COLUMN] if c in df.columns],
        "duplicate_rows": int(df.duplicated().sum()),
    }


def get_descriptive_statistics(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute descriptive statistics for numerical and categorical columns."""
    num_cols = [c for c in NUMERICAL_FEATURES + [SALARY_COLUMN] if c in df.columns]
    cat_cols = [c for c in CATEGORICAL_FEATURES + [TARGET_COLUMN] if c in df.columns]

    num_stats = df[num_cols].describe().T
    num_stats["median"] = df[num_cols].median()
    num_stats["iqr"] = df[num_cols].quantile(0.75) - df[num_cols].quantile(0.25)
    num_stats["skewness"] = df[num_cols].skew()

    cat_stats = df[cat_cols].describe().T
    return {
        "numerical": num_stats.round(4),
        "categorical": cat_stats,
    }


def get_missing_value_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize missing counts, percentages, and salary missingness by status."""
    missing_cnt = df.isnull().sum()
    missing_pct = (missing_cnt / len(df) * 100.0).round(2)
    return pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "non_null_count": df.notna().sum().astype(int),
            "missing_count": missing_cnt.astype(int),
            "missing_pct": missing_pct,
        }
    )


def get_placement_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return placement counts and percentages across all students."""
    counts = df[TARGET_COLUMN].value_counts().reindex(STATUS_ORDER, fill_value=0)
    total = len(df)
    return pd.DataFrame(
        {
            "status": counts.index,
            "count": counts.values.astype(int),
            "percentage": (counts.values / total * 100.0).round(2),
        }
    )


def get_numerical_distributions_by_status(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean, median, std, min, max, Q1, Q3 of numerical predictors by status."""
    rows: list[dict[str, Any]] = []
    for col in NUMERICAL_FEATURES:
        for status_val in STATUS_ORDER:
            subset = df.loc[df[TARGET_COLUMN] == status_val, col]
            rows.append(
                {
                    "feature": col,
                    "status": status_val,
                    "count": int(subset.count()),
                    "mean": round(float(subset.mean()), 2),
                    "median": round(float(subset.median()), 2),
                    "std": round(float(subset.std(ddof=1)), 2),
                    "min": round(float(subset.min()), 2),
                    "q25": round(float(subset.quantile(0.25)), 2),
                    "q75": round(float(subset.quantile(0.75)), 2),
                    "max": round(float(subset.max()), 2),
                }
            )
    return pd.DataFrame(rows)


def get_categorical_feature_distributions(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return frequency and percentage tables for each categorical feature."""
    distributions: dict[str, pd.DataFrame] = {}
    total = len(df)
    for col in CATEGORICAL_FEATURES:
        vc = df[col].value_counts()
        distributions[col] = pd.DataFrame(
            {
                col: vc.index,
                "count": vc.values.astype(int),
                "percentage": (vc.values / total * 100.0).round(2),
            }
        )
    return distributions


def get_placement_rate_by_category(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Calculate total, placed, not-placed counts and placement percentage by category."""
    if column not in df.columns:
        raise KeyError(f"Column {column!r} not found in DataFrame.")

    grouped = (
        df.groupby(column, dropna=False)[TARGET_COLUMN]
        .agg(
            total_students="count",
            placed=lambda s: int((s == "Placed").sum()),
            not_placed=lambda s: int((s == "Not Placed").sum()),
        )
        .reset_index()
    )
    grouped["placement_percentage"] = (
        grouped["placed"] / grouped["total_students"] * 100.0
    ).round(2)
    return grouped.sort_values(
        by=["placement_percentage", "total_students"],
        ascending=[False, False],
    ).reset_index(drop=True)


def get_all_categorical_placement_rates(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Calculate placement rate breakdowns for all categorical features."""
    return {col: get_placement_rate_by_category(df, col) for col in CATEGORICAL_FEATURES}


def get_correlation_matrix(
    df: pd.DataFrame,
    include_salary_for_placed: bool = False,
) -> pd.DataFrame:
    """
    Compute Pearson correlation matrix on numerical predictors.

    When include_salary_for_placed=True, restricts rows strictly to Placed
    students so Not Placed NaN salaries are never coerced or imputed.
    """
    if include_salary_for_placed:
        placed_df = df.loc[df[TARGET_COLUMN] == "Placed", NUMERICAL_FEATURES + [SALARY_COLUMN]]
        return placed_df.corr(method="pearson").round(4)
    return df[NUMERICAL_FEATURES].corr(method="pearson").round(4)


def get_salary_analysis_placed(df: pd.DataFrame) -> dict[str, Any]:
    """
    Analyze salary distribution strictly among Placed students.

    Excludes all Not Placed records (where salary is NaN / not applicable).
    """
    placed_df = df[df[TARGET_COLUMN] == "Placed"].copy()
    if placed_df[SALARY_COLUMN].isna().any():
        raise ValueError("Unexpected NaN salary found among Placed students.")

    salaries = placed_df[SALARY_COLUMN]
    q25 = float(salaries.quantile(0.25))
    q75 = float(salaries.quantile(0.75))

    summary = {
        "placed_count": int(len(placed_df)),
        "excluded_not_placed_count": int((df[TARGET_COLUMN] == "Not Placed").sum()),
        "mean": round(float(salaries.mean()), 2),
        "median": round(float(salaries.median()), 2),
        "std": round(float(salaries.std(ddof=1)), 2),
        "min": round(float(salaries.min()), 2),
        "q25": round(q25, 2),
        "q75": round(q75, 2),
        "iqr": round(q75 - q25, 2),
        "max": round(float(salaries.max()), 2),
        "skewness": round(float(salaries.skew()), 4),
    }

    breakdowns: dict[str, pd.DataFrame] = {}
    for group_col in ["specialisation", "degree_t", "workex", "gender"]:
        grp = (
            placed_df.groupby(group_col)[SALARY_COLUMN]
            .agg(
                placed_count="count",
                mean_salary="mean",
                median_salary="median",
                std_salary="std",
                min_salary="min",
                max_salary="max",
            )
            .reset_index()
        )
        for num_c in ["mean_salary", "median_salary", "std_salary", "min_salary", "max_salary"]:
            grp[num_c] = grp[num_c].round(2)
        breakdowns[group_col] = grp.sort_values("mean_salary", ascending=False).reset_index(drop=True)

    return {"summary": summary, "breakdowns": breakdowns}


def compute_statistical_comparisons(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Compute non-causal statistical comparisons between Placed and Not Placed groups.

    - Numerical features: Welch's two-sample t-test, Mann-Whitney U test, Cohen's d.
    - Categorical features: Chi-square test of independence and Cramer's V,
      flagging sparse expected cell counts (< 5).
    """
    placed_df = df[df[TARGET_COLUMN] == "Placed"]
    not_placed_df = df[df[TARGET_COLUMN] == "Not Placed"]

    num_rows: list[dict[str, Any]] = []
    for col in NUMERICAL_FEATURES:
        x1 = placed_df[col].to_numpy(dtype=float)
        x2 = not_placed_df[col].to_numpy(dtype=float)
        t_stat, t_pval = stats.ttest_ind(x1, x2, equal_var=False)
        u_stat, u_pval = stats.mannwhitneyu(x1, x2, alternative="two-sided")

        pooled_sd = np.sqrt(
            ((len(x1) - 1) * np.var(x1, ddof=1) + (len(x2) - 1) * np.var(x2, ddof=1))
            / (len(x1) + len(x2) - 2)
        )
        cohens_d = (np.mean(x1) - np.mean(x2)) / pooled_sd if pooled_sd > 0 else 0.0

        num_rows.append(
            {
                "feature": col,
                "placed_mean": round(float(np.mean(x1)), 2),
                "not_placed_mean": round(float(np.mean(x2)), 2),
                "mean_diff": round(float(np.mean(x1) - np.mean(x2)), 2),
                "placed_median": round(float(np.median(x1)), 2),
                "not_placed_median": round(float(np.median(x2)), 2),
                "welch_t": round(float(t_stat), 4),
                "welch_p_value": float(f"{t_pval:.6g}"),
                "mann_whitney_u": round(float(u_stat), 2),
                "mann_whitney_p_value": float(f"{u_pval:.6g}"),
                "cohens_d": round(float(cohens_d), 4),
            }
        )

    cat_rows: list[dict[str, Any]] = []
    for col in CATEGORICAL_FEATURES:
        contingency = pd.crosstab(df[col], df[TARGET_COLUMN])
        chi2, p_val, dof, expected = stats.chi2_contingency(contingency)
        n = contingency.to_numpy().sum()
        min_dim = min(contingency.shape) - 1
        cramers_v = np.sqrt(chi2 / (n * min_dim)) if n > 0 and min_dim > 0 else 0.0
        min_expected = float(expected.min())

        cat_rows.append(
            {
                "feature": col,
                "chi2": round(float(chi2), 4),
                "dof": int(dof),
                "p_value": float(f"{p_val:.6g}"),
                "cramers_v": round(float(cramers_v), 4),
                "min_expected_cell": round(min_expected, 2),
                "low_expected_warning": bool(min_expected < 5.0),
            }
        )

    return {
        "numerical_tests": pd.DataFrame(num_rows),
        "categorical_tests": pd.DataFrame(cat_rows),
    }


def _configure_plot_style() -> None:
    """Apply clean, consistent Seaborn/Matplotlib styling for report figures."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["savefig.dpi"] = 180
    plt.rcParams["axes.titleweight"] = "bold"


def _save_figure(fig: plt.Figure, output_path: Path) -> Path:
    """Save figure tightly and close to release memory."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_numerical_by_status(
    df: pd.DataFrame,
    column: str,
    title: str,
    output_path: Path,
) -> Path:
    """Create a 2-panel histogram/KDE and boxplot comparing a numerical score by status."""
    label = FEATURE_LABELS.get(column, column)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    sns.histplot(
        data=df,
        x=column,
        hue=TARGET_COLUMN,
        hue_order=STATUS_ORDER,
        palette=STATUS_PALETTE,
        kde=True,
        stat="density",
        common_norm=False,
        alpha=0.45,
        ax=axes[0],
    )
    axes[0].set_title(f"{title} — Distribution")
    axes[0].set_xlabel(label)
    axes[0].set_ylabel("Density")

    sns.boxplot(
        data=df,
        x=TARGET_COLUMN,
        y=column,
        order=STATUS_ORDER,
        hue=TARGET_COLUMN,
        palette=STATUS_PALETTE,
        legend=False,
        width=0.5,
        ax=axes[1],
    )
    axes[1].set_title(f"{title} — Group Comparison")
    axes[1].set_xlabel("Placement Status")
    axes[1].set_ylabel(label)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_figure(fig, output_path)


def _plot_categorical_vs_placement(
    df: pd.DataFrame,
    column: str,
    title: str,
    output_path: Path,
) -> Path:
    """Create a 2-panel grouped countplot and placement-rate bar chart."""
    label = FEATURE_LABELS.get(column, column)
    rate_df = get_placement_rate_by_category(df, column)
    category_order = rate_df[column].tolist()

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    sns.countplot(
        data=df,
        x=column,
        order=category_order,
        hue=TARGET_COLUMN,
        hue_order=STATUS_ORDER,
        palette=STATUS_PALETTE,
        ax=axes[0],
    )
    axes[0].set_title(f"{title} — Counts")
    axes[0].set_xlabel(label)
    axes[0].set_ylabel("Number of Students")
    axes[0].legend(title="Status")
    for container in axes[0].containers:
        axes[0].bar_label(container, padding=2, fontsize=9)

    bars = axes[1].bar(
        rate_df[column].astype(str),
        rate_df["placement_percentage"],
        color="#2B6CB0",
        width=0.55,
    )
    axes[1].set_title(f"{title} — Placement Rate (%)")
    axes[1].set_xlabel(label)
    axes[1].set_ylabel("Placement Percentage (%)")
    axes[1].set_ylim(0, 112)
    for bar, (_, row) in zip(bars, rate_df.iterrows()):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 2.0,
            f"{row['placement_percentage']:.1f}%\n(n={int(row['total_students'])})",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    return _save_figure(fig, output_path)


def generate_all_eda_figures(
    df: pd.DataFrame,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate and save all 13 required EDA figures into reports/figures/."""
    _configure_plot_style()
    saved_paths: list[Path] = []

    # 1. Overall placement distribution
    dist_df = get_placement_distribution(df)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    bars = ax.bar(
        dist_df["status"],
        dist_df["count"],
        color=[STATUS_PALETTE[s] for s in dist_df["status"]],
        width=0.5,
    )
    ax.set_title("Overall Campus Placement Distribution (n = 215)")
    ax.set_xlabel("Placement Status")
    ax.set_ylabel("Number of Students")
    ax.set_ylim(0, max(dist_df["count"]) * 1.18)
    for bar, (_, row) in zip(bars, dist_df.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 3,
            f"{int(row['count'])} ({row['percentage']:.2f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    saved_paths.append(
        _save_figure(fig, figures_dir / "01_overall_placement_distribution.png")
    )

    # 2. Gender vs placement
    saved_paths.append(
        _plot_categorical_vs_placement(
            df,
            "gender",
            "Gender versus Placement",
            figures_dir / "02_gender_vs_placement.png",
        )
    )

    # 3-7. Numerical distributions by placement status
    numerical_specs = [
        ("ssc_p", "SSC Percentage Distribution by Placement Status", "03_ssc_p_by_placement.png"),
        ("hsc_p", "HSC Percentage Distribution by Placement Status", "04_hsc_p_by_placement.png"),
        ("degree_p", "Degree Percentage Distribution by Placement Status", "05_degree_p_by_placement.png"),
        ("etest_p", "Employability Test Score versus Placement", "06_etest_p_vs_placement.png"),
        ("mba_p", "MBA Percentage versus Placement", "07_mba_p_vs_placement.png"),
    ]
    for col, title, filename in numerical_specs:
        saved_paths.append(
            _plot_numerical_by_status(df, col, title, figures_dir / filename)
        )

    # 8-10. Work experience, Degree type, Specialisation vs placement
    categorical_specs = [
        ("workex", "Work Experience versus Placement", "08_workex_vs_placement.png"),
        ("degree_t", "Degree Type versus Placement", "09_degree_t_vs_placement.png"),
        ("specialisation", "MBA Specialisation versus Placement", "10_specialisation_vs_placement.png"),
    ]
    for col, title, filename in categorical_specs:
        saved_paths.append(
            _plot_categorical_vs_placement(df, col, title, figures_dir / filename)
        )

    # 11. Numerical feature correlation heatmap (All students + Placed-only with salary)
    corr_all = get_correlation_matrix(df, include_salary_for_placed=False)
    corr_placed = get_correlation_matrix(df, include_salary_for_placed=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.heatmap(
        corr_all,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        ax=axes[0],
    )
    axes[0].set_title("All Students (n = 215): Score Correlations")

    sns.heatmap(
        corr_placed,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        ax=axes[1],
    )
    axes[1].set_title("Placed Students Only (n = 148): Scores & Salary")
    fig.suptitle("Numerical Feature Correlation Heatmaps", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    saved_paths.append(
        _save_figure(fig, figures_dir / "11_numerical_correlation_heatmap.png")
    )

    # 12. Salary distribution among placed students only
    placed_df = df[df[TARGET_COLUMN] == "Placed"]
    salary_stats = get_salary_analysis_placed(df)["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    sns.histplot(
        placed_df[SALARY_COLUMN],
        bins=18,
        kde=True,
        color="#2B6CB0",
        ax=axes[0],
    )
    axes[0].axvline(
        salary_stats["mean"],
        color="#D95F02",
        linestyle="--",
        linewidth=1.8,
        label=f"Mean: {salary_stats['mean']:,.0f}",
    )
    axes[0].axvline(
        salary_stats["median"],
        color="#2E8B57",
        linestyle="-",
        linewidth=1.8,
        label=f"Median: {salary_stats['median']:,.0f}",
    )
    axes[0].set_title("Salary Distribution (Placed Students, n = 148)")
    axes[0].set_xlabel("Annual Salary (INR)")
    axes[0].set_ylabel("Number of Placed Students")
    axes[0].legend()

    sns.boxplot(
        data=placed_df,
        x="specialisation",
        y=SALARY_COLUMN,
        hue="specialisation",
        palette="Set2",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Placed Salary by MBA Specialisation (n = 148)")
    axes[1].set_xlabel("MBA Specialisation")
    axes[1].set_ylabel("Annual Salary (INR)")

    fig.suptitle(
        "Salary Analysis (Placed Students Only — Not Placed Excluded)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    saved_paths.append(
        _save_figure(fig, figures_dir / "12_salary_distribution_placed.png")
    )

    # 13. Average academic percentages by placement status
    avg_df = (
        df.groupby(TARGET_COLUMN)[NUMERICAL_FEATURES]
        .mean()
        .loc[STATUS_ORDER]
        .reset_index()
        .melt(id_vars=TARGET_COLUMN, var_name="metric", value_name="mean_percentage")
    )
    metric_labels = {
        "ssc_p": "SSC %",
        "hsc_p": "HSC %",
        "degree_p": "Degree %",
        "etest_p": "Employability Test %",
        "mba_p": "MBA %",
    }
    avg_df["metric_label"] = avg_df["metric"].map(metric_labels)

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    sns.barplot(
        data=avg_df,
        x="metric_label",
        y="mean_percentage",
        hue=TARGET_COLUMN,
        hue_order=STATUS_ORDER,
        palette=STATUS_PALETTE,
        ax=ax,
    )
    ax.set_title("Average Academic & Employability Percentages by Placement Status")
    ax.set_xlabel("Assessment Stage")
    ax.set_ylabel("Mean Score (%)")
    ax.set_ylim(0, 92)
    ax.legend(title="Placement Status")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=3, fontsize=9)
    saved_paths.append(
        _save_figure(fig, figures_dir / "13_avg_academic_percentages_by_status.png")
    )

    return saved_paths


def run_full_eda(
    csv_path: Path = CLEANED_CSV_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Execute full statistical EDA and generate all 13 visualizations."""
    df = load_cleaned_data(csv_path)
    overview = get_dataset_overview(df)
    descriptive = get_descriptive_statistics(df)
    missing = get_missing_value_analysis(df)
    placement_dist = get_placement_distribution(df)
    numerical_by_status = get_numerical_distributions_by_status(df)
    categorical_dists = get_categorical_feature_distributions(df)
    placement_rates = get_all_categorical_placement_rates(df)
    corr_all = get_correlation_matrix(df, include_salary_for_placed=False)
    corr_placed = get_correlation_matrix(df, include_salary_for_placed=True)
    salary_placed = get_salary_analysis_placed(df)
    stat_tests = compute_statistical_comparisons(df)
    figure_paths = generate_all_eda_figures(df, figures_dir=figures_dir)

    return {
        "overview": overview,
        "descriptive": descriptive,
        "missing": missing,
        "placement_distribution": placement_dist,
        "numerical_by_status": numerical_by_status,
        "categorical_distributions": categorical_dists,
        "placement_rates": placement_rates,
        "correlation_all": corr_all,
        "correlation_placed": corr_placed,
        "salary_placed": salary_placed,
        "statistical_tests": stat_tests,
        "figure_paths": figure_paths,
    }


def main() -> None:
    """CLI entry point to execute EDA and print verified calculations."""
    results = run_full_eda()
    print("=" * 76)
    print("EXPLORATORY DATA ANALYSIS — VERIFIED OUTPUTS")
    print("=" * 76)
    ov = results["overview"]
    print(f"Dataset: {ov['rows']} rows x {ov['columns']} columns | Duplicates: {ov['duplicate_rows']}")

    print("\n--- Overall Placement Distribution ---")
    print(results["placement_distribution"].to_string(index=False))

    print("\n--- Missing Value Analysis ---")
    print(results["missing"].to_string())

    print("\n--- Descriptive Statistics (Numerical) ---")
    print(results["descriptive"]["numerical"].to_string())

    print("\n--- Numerical Metrics by Placement Status ---")
    print(results["numerical_by_status"].to_string(index=False))

    print("\n--- Placement Rates by Category ---")
    for col, rate_df in results["placement_rates"].items():
        print(f"\n[{col}]")
        print(rate_df.to_string(index=False))

    print("\n--- Statistical Comparisons (Numerical: Placed vs Not Placed) ---")
    print(results["statistical_tests"]["numerical_tests"].to_string(index=False))

    print("\n--- Statistical Comparisons (Categorical: Chi-Square vs Status) ---")
    print(results["statistical_tests"]["categorical_tests"].to_string(index=False))

    print("\n--- Correlation Matrix (All Students: 5 Predictors) ---")
    print(results["correlation_all"].to_string())

    print("\n--- Correlation Matrix (Placed Only: 5 Predictors + Salary) ---")
    print(results["correlation_placed"].to_string())

    print("\n--- Salary Analysis (Placed Students Only) ---")
    print("Summary:", results["salary_placed"]["summary"])
    for grp_col, grp_df in results["salary_placed"]["breakdowns"].items():
        print(f"\nSalary by {grp_col}:")
        print(grp_df.to_string(index=False))

    print(f"\nGenerated {len(results['figure_paths'])} figures:")
    for p in results["figure_paths"]:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
