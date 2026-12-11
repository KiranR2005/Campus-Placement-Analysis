"""
Dynamic Custom Dashboard Builder logic & config persistence (Phase 10).

Supports Bar, Line, Pie, Histogram, Scatter, Box, Heatmap, and Table outputs,
plus saving, loading, and resetting dashboard configurations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BUILDER_CONFIG_PATH = PROJECT_ROOT / "data" / "dashboard_configs.json"

SUPPORTED_CHART_TYPES = [
    "Bar",
    "Line",
    "Pie",
    "Histogram",
    "Scatter",
    "Box",
    "Heatmap",
    "Table",
]


def default_builder_config() -> dict[str, Any]:
    """Return sensible default configuration for the Custom Dashboard Builder."""
    return {
        "x_col": "branch",
        "y_col": "salary_lpa",
        "chart_type": "Bar",
        "agg_func": "mean",
        "color_col": "None",
    }


def load_saved_configs(config_path: Path = BUILDER_CONFIG_PATH) -> dict[str, dict[str, Any]]:
    """Load saved custom dashboard configurations from JSON."""
    if not config_path.exists():
        return {}
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_builder_config(
    name: str,
    config: dict[str, Any],
    config_path: Path = BUILDER_CONFIG_PATH,
) -> dict[str, dict[str, Any]]:
    """Persist a named custom dashboard configuration to disk."""
    clean_name = str(name).strip()
    if not clean_name:
        raise ValueError("Configuration name cannot be empty.")
    configs = load_saved_configs(config_path)
    configs[clean_name] = dict(config)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(configs, indent=2), encoding="utf-8")
    return configs


def build_custom_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str | None,
    chart_type: str,
    agg_func: str = "mean",
    color_col: str | None = None,
) -> tuple[go.Figure | None, pd.DataFrame]:
    """
    Build an interactive Plotly chart and aggregated table from user selections.
    Returns (figure_or_None_for_Table, backing_dataframe).
    """
    if df.empty:
        return None, pd.DataFrame()
    if chart_type not in SUPPORTED_CHART_TYPES:
        raise ValueError(f"Unsupported chart type: {chart_type!r}")

    color_arg = None if (not color_col or color_col == "None" or color_col not in df.columns) else color_col

    if chart_type == "Table":
        cols = [c for c in [x_col, y_col, color_arg] if c and c in df.columns]
        cols = list(dict.fromkeys(cols))
        return None, df[cols].head(200)

    if chart_type == "Histogram":
        fig = px.histogram(df, x=x_col, color=color_arg, marginal="box", title=f"Distribution of {x_col}")
        return fig, df[[x_col]].describe().reset_index()

    if chart_type == "Scatter":
        y_use = y_col if y_col and y_col in df.columns else x_col
        sample = df.head(1500)
        fig = px.scatter(sample, x=x_col, y=y_use, color=color_arg, opacity=0.7, title=f"{y_use} vs {x_col}")
        return fig, sample[[x_col, y_use]].head(50)

    if chart_type == "Box":
        y_use = y_col if y_col and y_col in df.columns else x_col
        fig = px.box(df, x=x_col, y=y_use, color=color_arg, title=f"{y_use} by {x_col}")
        return fig, df.groupby(x_col)[y_use].describe().round(2).reset_index()

    if chart_type == "Heatmap":
        num_cols = df.select_dtypes(include=["number"]).columns.tolist()
        if len(num_cols) >= 2:
            corr = df[num_cols].corr().round(2)
            fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Numeric Correlation Heatmap")
            return fig, corr.reset_index()
        ctab = pd.crosstab(df[x_col], df[y_col] if y_col else df[x_col])
        fig = px.imshow(ctab, text_auto=True, title=f"Cross-tab Heatmap: {x_col}")
        return fig, ctab.reset_index()

    # Bar, Line, Pie use grouped aggregation
    if not y_col or y_col not in df.columns or not pd.api.types.is_numeric_dtype(df[y_col]) or agg_func == "count":
        agg_df = df.groupby(x_col, dropna=False).size().reset_index(name="count")
        y_metric = "count"
    else:
        group_cols = [x_col] + ([color_arg] if color_arg and color_arg != x_col else [])
        agg_df = getattr(df.groupby(group_cols, dropna=False)[y_col], agg_func)().reset_index(name=f"{agg_func}_{y_col}")
        y_metric = f"{agg_func}_{y_col}"
        agg_df[y_metric] = agg_df[y_metric].round(2)

    if chart_type == "Bar":
        fig = px.bar(agg_df, x=x_col, y=y_metric, color=color_arg if color_arg in agg_df.columns else None, barmode="group", text=y_metric, title=f"{y_metric} by {x_col}")
        return fig, agg_df
    if chart_type == "Line":
        fig = px.line(agg_df.sort_values(x_col), x=x_col, y=y_metric, color=color_arg if color_arg in agg_df.columns else None, markers=True, title=f"{y_metric} trend by {x_col}")
        return fig, agg_df
    if chart_type == "Pie":
        pie_df = agg_df.groupby(x_col, as_index=False)[y_metric].sum()
        fig = px.pie(pie_df, names=x_col, values=y_metric, hole=0.4, title=f"{y_metric} share by {x_col}")
        return fig, pie_df

    return None, agg_df
