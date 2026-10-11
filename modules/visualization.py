"""
Visualization Module for Student Attendance & Performance Dashboard
Generates interactive Plotly figures and polished Seaborn/Matplotlib charts.
All charts include informative titles, styled hover data, and responsive layout.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Optional, List, Dict, Any


COLOR_PALETTE = px.colors.qualitative.Plotly
PRIMARY_COLOR = "#2563EB"    # Royal Blue
SECONDARY_COLOR = "#10B981"  # Emerald Green
ACCENT_COLOR = "#F59E0B"     # Amber
DANGER_COLOR = "#EF4444"     # Rose Red


def plot_distribution(
    df: pd.DataFrame,
    col: str,
    title: Optional[str] = None,
    color: str = PRIMARY_COLOR
) -> go.Figure:
    """
    Plots a histogram/density distribution for numeric data
    or a bar distribution for categorical data.
    """
    if df is None or col not in df.columns or df[col].dropna().empty:
        fig = go.Figure()
        fig.add_annotation(text="No data available for distribution", showarrow=False)
        return fig

    clean_series = df[col].dropna()

    if pd.api.types.is_numeric_dtype(clean_series):
        fig = px.histogram(
            df,
            x=col,
            marginal="box",
            nbins=25,
            color_discrete_sequence=[color],
            title=title or f"Distribution of {col}",
            opacity=0.85
        )
        fig.update_layout(
            xaxis_title=col,
            yaxis_title="Count",
            template="plotly_white",
            margin=dict(l=40, r=40, t=50, b=40)
        )
    else:
        # Categorical bar chart with sorted counts or natural categories
        counts = clean_series.value_counts().reset_index()
        counts.columns = [col, "Count"]
        fig = px.bar(
            counts,
            x=col,
            y="Count",
            text="Count",
            color_discrete_sequence=[color],
            title=title or f"Frequency of {col}"
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(
            xaxis_title=col,
            yaxis_title="Count",
            template="plotly_white",
            xaxis_tickangle=-30,
            margin=dict(l=40, r=40, t=50, b=60)
        )

    return fig


def plot_scatter_with_trendline(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: Optional[str] = None,
    title: Optional[str] = None
) -> go.Figure:
    """
    Scatter plot between two continuous variables with OLS linear trendline.
    """
    if df is None or x_col not in df.columns or y_col not in df.columns:
        fig = go.Figure()
        fig.add_annotation(text="Selected columns unavailable for scatter plot", showarrow=False)
        return fig

    sub_df = df[[x_col, y_col] + ([color_col] if color_col and color_col in df.columns else [])].dropna()
    if sub_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No complete pairs to plot", showarrow=False)
        return fig

    fig = px.scatter(
        sub_df,
        x=x_col,
        y=y_col,
        color=color_col if color_col and color_col in df.columns else None,
        trendline="ols",
        title=title or f"{y_col} vs {x_col}",
        template="plotly_white",
        opacity=0.85,
        hover_data=sub_df.columns.tolist()
    )
    fig.update_layout(
        xaxis_title=x_col,
        yaxis_title=y_col,
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig


def plot_subject_boxplots(
    df: pd.DataFrame,
    subject_cols: List[str],
    group_col: Optional[str] = None,
    title: str = "Subject-Wise Score Distributions"
) -> go.Figure:
    """
    Box/violin plots comparing multiple examination subjects side-by-side.
    """
    available_cols = [c for c in subject_cols if c in df.columns]
    if not available_cols:
        fig = go.Figure()
        fig.add_annotation(text="Subject columns not found in dataset", showarrow=False)
        return fig

    melt_cols = available_cols + ([group_col] if group_col and group_col in df.columns else [])
    melted = df[melt_cols].melt(
        id_vars=[group_col] if group_col and group_col in df.columns else None,
        value_vars=available_cols,
        var_name="Subject",
        value_name="Score"
    ).dropna()

    fig = px.box(
        melted,
        x="Subject",
        y="Score",
        color=group_col if group_col and group_col in df.columns else "Subject",
        points="outliers",
        title=title,
        template="plotly_white"
    )
    fig.update_layout(
        xaxis_title="Subject",
        yaxis_title="Examination Score (0-100)",
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig


def plot_group_breakdown_bars(
    df: pd.DataFrame,
    group_col: str,
    val_col: str,
    agg: str = "mean",
    title: Optional[str] = None
) -> go.Figure:
    """
    Bar chart showing average or median of a metric across categories.
    """
    if df is None or group_col not in df.columns or val_col not in df.columns:
        fig = go.Figure()
        fig.add_annotation(text="Columns not available for group breakdown", showarrow=False)
        return fig

    agg_fn = np.mean if agg == "mean" else np.median
    grouped = df.groupby(group_col)[val_col].agg(['count', agg_fn]).reset_index()
    grouped.columns = [group_col, "Count", "Value"]
    grouped = grouped.sort_values(by="Value", ascending=False)

    fig = px.bar(
        grouped,
        x=group_col,
        y="Value",
        text=grouped["Value"].round(1),
        color="Value",
        color_continuous_scale="Viridis",
        title=title or f"{agg.capitalize()} {val_col} by {group_col}",
        template="plotly_white"
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        xaxis_title=group_col,
        yaxis_title=f"{agg.capitalize()} {val_col}",
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig


def plot_correlation_heatmap(
    corr_df: pd.DataFrame,
    title: str = "Correlation Matrix Heatmap"
) -> go.Figure:
    """
    Interactive annotated correlation heatmap.
    """
    if corr_df is None or corr_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="Correlation matrix is empty", showarrow=False)
        return fig

    fig = px.imshow(
        corr_df,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title=title
    )
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=50, r=50, t=50, b=50)
    )
    return fig


def plot_side_by_side_bars(
    df1_counts: pd.DataFrame,
    df2_counts: pd.DataFrame,
    cat_col: str,
    pct_col: str,
    label1: str = "Primary Dataset",
    label2: str = "Secondary Dataset",
    title: str = "Primary vs Secondary Dataset Comparison"
) -> go.Figure:
    """
    Side-by-side comparative bar chart between two datasets for matched categories.
    """
    d1 = df1_counts.copy()
    d1["Dataset"] = label1
    d2 = df2_counts.copy()
    d2["Dataset"] = label2

    merged = pd.concat([d1, d2], ignore_index=True)

    fig = px.bar(
        merged,
        x=cat_col,
        y=pct_col,
        color="Dataset",
        barmode="group",
        text=merged[pct_col].round(1).astype(str) + "%",
        color_discrete_map={label1: PRIMARY_COLOR, label2: SECONDARY_COLOR},
        title=title,
        template="plotly_white"
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        xaxis_title="Category",
        yaxis_title="Percentage of Dataset (%)",
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig
