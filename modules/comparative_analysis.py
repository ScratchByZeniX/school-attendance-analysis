"""
Comparative Analysis Module
Bridges Primary survey data (categorical bands, n=28) and Secondary benchmark data (continuous, n=250).
Handles column mapping, aligned categorical binning, side-by-side metric tables,
and methodological compatibility reporting.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple, Optional


ATTENDANCE_BINS = [0.0, 60.0, 75.0, 85.0, 95.0, 100.01]
ATTENDANCE_LABELS = ["Below 60%", "60-74%", "75-84%", "85-94%", "95-100%"]

EXAM_BINS = [0.0, 40.0, 60.0, 75.0, 90.0, 100.01]
EXAM_LABELS = ["Below 40%", "40-59%", "60-74%", "75-89%", "90-100%"]


def detect_default_mappings(
    primary_cols: List[str],
    secondary_cols: List[str]
) -> Dict[str, Tuple[Optional[str], Optional[str]]]:
    """
    Detects reasonable default mapping candidates between primary and secondary datasets.
    """
    mappings: Dict[str, Tuple[Optional[str], Optional[str]]] = {
        "attendance": (None, None),
        "performance": (None, None),
        "grade_level": (None, None)
    }

    # Find attendance column in primary
    for col in primary_cols:
        col_l = col.lower()
        if "attendance" in col_l and ("percent" in col_l or "approximate" in col_l or "5." in col_l):
            mappings["attendance"] = (col, None)
            break

    # Find attendance in secondary
    for col in secondary_cols:
        col_l = col.lower()
        if "attendance" in col_l:
            p_col = mappings["attendance"][0]
            mappings["attendance"] = (p_col, col)
            break

    # Find performance in primary
    for col in primary_cols:
        col_l = col.lower()
        if "examination" in col_l or "percentage in the last" in col_l or "9." in col_l:
            mappings["performance"] = (col, None)
            break

    # Find performance in secondary
    for col in secondary_cols:
        col_l = col.lower()
        if col in ["composite_score", "average_score", "math_score"]:
            p_col = mappings["performance"][0]
            mappings["performance"] = (p_col, col)
            break

    # Find grade level in primary
    for col in primary_cols:
        col_l = col.lower()
        if "class" in col_l or "grade" in col_l or "1." in col_l:
            mappings["grade_level"] = (col, None)
            break

    # Find grade level in secondary
    for col in secondary_cols:
        col_l = col.lower()
        if "grade" in col_l or "class" in col_l:
            p_col = mappings["grade_level"][0]
            mappings["grade_level"] = (p_col, col)
            break

    return mappings


def align_secondary_attendance_to_bands(series: pd.Series) -> pd.Series:
    """
    Bins continuous secondary attendance percentage (0-100) into survey-aligned bands.
    """
    numeric_s = pd.to_numeric(series, errors='coerce')
    binned = pd.cut(numeric_s, bins=ATTENDANCE_BINS, labels=ATTENDANCE_LABELS, right=False)
    return binned.astype(str)


def align_secondary_scores_to_bands(series: pd.Series) -> pd.Series:
    """
    Bins continuous secondary examination scores (0-100) into survey-aligned performance bands.
    """
    numeric_s = pd.to_numeric(series, errors='coerce')
    binned = pd.cut(numeric_s, bins=EXAM_BINS, labels=EXAM_LABELS, right=False)
    return binned.astype(str)


def standardize_grade_level(series: pd.Series) -> pd.Series:
    """
    Standardizes Class/Grade labels (e.g., 'Class 10' -> 'Grade 10').
    """
    return series.astype(str).str.replace("Class", "Grade", regex=False).str.strip()


def build_categorical_comparison(
    primary_series: pd.Series,
    secondary_aligned_series: pd.Series,
    category_order: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Constructs aligned frequency and percentage tables for two categorical series.
    """
    p_counts = primary_series.value_counts()
    p_pcts = (p_counts / len(primary_series.dropna()) * 100).round(1)

    s_counts = secondary_aligned_series.value_counts()
    s_pcts = (s_counts / len(secondary_aligned_series.dropna()) * 100).round(1)

    all_cats = list(category_order) if category_order else list(set(p_counts.index.tolist() + s_counts.index.tolist()))

    rows = []
    for cat in all_cats:
        c_p = int(p_counts.get(cat, 0))
        pct_p = float(p_pcts.get(cat, 0.0))
        c_s = int(s_counts.get(cat, 0))
        pct_s = float(s_pcts.get(cat, 0.0))

        rows.append({
            "Category": cat,
            "Primary Count (n=28)": c_p,
            "Primary %": pct_p,
            "Secondary Count (n=250)": c_s,
            "Secondary %": pct_s,
            "Percentage Point Diff": round(pct_p - pct_s, 1)
        })

    comp_df = pd.DataFrame(rows)

    # Prepare plotting format
    p_plot = comp_df[["Category", "Primary %"]].rename(columns={"Primary %": "Percentage"})
    p_plot["Dataset"] = "Primary Survey (n=28)"

    s_plot = comp_df[["Category", "Secondary %"]].rename(columns={"Secondary %": "Percentage"})
    s_plot["Dataset"] = "Secondary Public (n=250)"

    plot_df = pd.concat([p_plot, s_plot], ignore_index=True)

    return comp_df, plot_df


def generate_methodological_comparison_card() -> Dict[str, Any]:
    """
    Returns methodological metadata contrasting primary and secondary datasets.
    """
    return {
        "primary": {
            "source": "Student Perception Survey via Google Form / Excel",
            "sample_size": "28 responses",
            "sampling_method": "Non-probability convenience sampling (students enrolled across classes 8–12)",
            "measurement_type": "Ordinal categorical bands and Likert scale self-reports",
            "strengths": "Directly captures subjective qualitative factors, reasons for absence, study habits, and student suggestions",
            "limitations": "Small sample size (n=28), potential self-reporting and recall bias, voluntary response bias"
        },
        "secondary": {
            "source": "Public Educational Repository / Secondary Benchmark Data",
            "sample_size": "250 student records",
            "sampling_method": "Standardized academic dataset / simulated observational cohort",
            "measurement_type": "Continuous ratio-scale metrics (exact scores 0–100, attendance percentage)",
            "strengths": "Larger sample size (n=250), granular subject breakdowns (Math, Science, English), zero missing records",
            "limitations": "Lacks psychological / contextual survey responses (reasons for absence, home study hours, motivation)"
        }
    }
