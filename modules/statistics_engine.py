"""
Statistical Analysis Engine
Computes parametric and non-parametric descriptive statistics,
categorical frequency distributions, inferential tests (t-test, ANOVA, Mann-Whitney, Chi-Square),
correlation matrices, and generates human-readable interpretations.
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, Any, List, Optional, Tuple


def calculate_numerical_summary(
    df: pd.DataFrame,
    exclude_cols: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Computes comprehensive descriptive statistics for all valid numerical variables.
    Excludes identifier columns (e.g., student_id, id).
    """
    if df is None or df.empty:
        return pd.DataFrame()

    if exclude_cols is None:
        exclude_cols = []

    # Filter out IDs and timestamps
    valid_cols = []
    for col in df.columns:
        col_lower = str(col).lower()
        if col in exclude_cols or "id" in col_lower or "timestamp" in col_lower:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            # Ensure not a binary constant or trivial ID
            if df[col].nunique() > 1:
                valid_cols.append(col)

    if not valid_cols:
        return pd.DataFrame()

    results = []
    for col in valid_cols:
        series = df[col].dropna()
        n = len(series)
        if n == 0:
            continue

        mean_val = float(series.mean())
        median_val = float(series.median())
        mode_series = series.mode()
        mode_val = float(mode_series.iloc[0]) if not mode_series.empty else np.nan
        min_val = float(series.min())
        max_val = float(series.max())
        range_val = max_val - min_val
        var_val = float(series.var(ddof=1)) if n > 1 else 0.0
        std_val = float(series.std(ddof=1)) if n > 1 else 0.0
        q25 = float(series.quantile(0.25))
        q75 = float(series.quantile(0.75))
        iqr_val = q75 - q25
        skew_val = float(series.skew()) if n > 2 else 0.0

        results.append({
            "Variable": col,
            "Count (n)": n,
            "Mean": round(mean_val, 2),
            "Median": round(median_val, 2),
            "Mode": round(mode_val, 2) if not np.isnan(mode_val) else "N/A",
            "Std Dev (s)": round(std_val, 2),
            "Variance (s²)": round(var_val, 2),
            "Min": round(min_val, 2),
            "Max": round(max_val, 2),
            "Range": round(range_val, 2),
            "IQR": round(iqr_val, 2),
            "Skewness": round(skew_val, 2)
        })

    return pd.DataFrame(results)


def calculate_categorical_summary(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """
    Computes frequency distribution, percentages, and cumulative percentages
    for a given categorical variable.
    """
    if df is None or df.empty or column not in df.columns:
        return pd.DataFrame()

    counts = df[column].value_counts(dropna=False)
    total = len(df)

    res = []
    cum_pct = 0.0
    for val, count in counts.items():
        label = str(val) if pd.notna(val) else "[Missing / Blank]"
        pct = round(count / total * 100, 2)
        cum_pct = round(cum_pct + pct, 2)
        res.append({
            "Category": label,
            "Frequency": count,
            "Percentage (%)": pct,
            "Cumulative (%)": min(cum_pct, 100.0)
        })

    return pd.DataFrame(res)


def calculate_crosstab_analysis(
    df: pd.DataFrame,
    col_x: str,
    col_y: str
) -> Dict[str, Any]:
    """
    Computes a cross-tabulation table between two categorical variables
    with Chi-Square test of independence and cell frequency warnings.
    """
    if df is None or col_x not in df.columns or col_y not in df.columns:
        return {}

    sub_df = df[[col_x, col_y]].dropna()
    if len(sub_df) < 5:
        return {"error": "Insufficient valid observations for cross-tabulation."}

    ct = pd.crosstab(sub_df[col_x], sub_df[col_y], margins=True, margins_name="Total")
    ct_pct = pd.crosstab(sub_df[col_x], sub_df[col_y], normalize='index').round(4) * 100

    # Chi-square test (on non-margin table)
    ct_raw = pd.crosstab(sub_df[col_x], sub_df[col_y])
    chi2, p_val, dof, expected = stats.chi2_contingency(ct_raw)

    cells_below_5 = (expected < 5).sum()
    pct_below_5 = round(cells_below_5 / expected.size * 100, 1)

    interpretation = (
        f"Chi-square test of independence yielded χ² = {chi2:.2f}, df = {dof}, p-value = {p_val:.4f}. "
    )
    if p_val < 0.05:
        interpretation += "The relationship is statistically significant at the α = 0.05 level."
    else:
        interpretation += "No statistically significant association was detected (p ≥ 0.05)."

    warning = ""
    if pct_below_5 > 20:
        warning = (
            f"Notice: {pct_below_5}% of contingency cells have expected counts < 5. "
            "Chi-Square approximation is sensitive to small sample sizes; results should be interpreted descriptively."
        )

    return {
        "crosstab_counts": ct,
        "crosstab_percentages": ct_pct,
        "chi2": round(chi2, 3),
        "p_value": round(p_val, 4),
        "dof": dof,
        "warning": warning,
        "interpretation": interpretation
    }


def calculate_correlations(
    df: pd.DataFrame,
    method: str = "pearson",
    cols: Optional[List[str]] = None
) -> pd.DataFrame:
    """
    Calculates pairwise correlation matrix for numerical variables.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    if cols:
        num_df = df[cols].select_dtypes(include=[np.number])
    else:
        num_df = df.select_dtypes(include=[np.number])
        # Drop ID columns
        id_cols = [c for c in num_df.columns if "id" in str(c).lower()]
        num_df = num_df.drop(columns=id_cols, errors='ignore')

    if num_df.shape[1] < 2:
        return pd.DataFrame()

    return num_df.corr(method=method).round(3)


def calculate_attendance_performance_correlation(
    df: pd.DataFrame,
    attendance_col: str,
    score_col: str
) -> Dict[str, Any]:
    """
    Calculates Pearson and Spearman correlation between attendance and score,
    providing p-values, sample size, and substantive interpretation.
    """
    sub_df = df[[attendance_col, score_col]].dropna()
    # Check if numeric
    if not (pd.api.types.is_numeric_dtype(sub_df[attendance_col]) and pd.api.types.is_numeric_dtype(sub_df[score_col])):
        return {
            "error": "Both variables must be numeric continuous measurements for Pearson/Spearman correlation."
        }

    n = len(sub_df)
    if n < 4:
        return {"error": f"Sample size (n={n}) is too small to calculate correlation."}

    x = sub_df[attendance_col]
    y = sub_df[score_col]

    r_p, p_p = stats.pearsonr(x, y)
    r_s, p_s = stats.spearmanr(x, y)

    # Strength interpretation
    abs_r = abs(r_p)
    if abs_r < 0.2:
        strength = "very weak / negligible"
    elif abs_r < 0.4:
        strength = "weak"
    elif abs_r < 0.6:
        strength = "moderate"
    elif abs_r < 0.8:
        strength = "strong"
    else:
        strength = "very strong"

    direction = "positive" if r_p > 0 else "negative"
    sig_text = "statistically significant (p < 0.05)" if p_p < 0.05 else "not statistically significant (p ≥ 0.05)"

    interpretation = (
        f"Pearson r = {r_p:.3f} (p = {p_p:.4f}) indicates a {strength} {direction} linear relationship "
        f"which is {sig_text} for sample size n = {n}. "
        f"Spearman rank correlation ρ = {r_s:.3f} (p = {p_s:.4f}) reflects monotonic alignment."
    )

    return {
        "n": n,
        "pearson_r": round(r_p, 3),
        "pearson_p": round(p_p, 4),
        "spearman_rho": round(r_s, 3),
        "spearman_p": round(p_s, 4),
        "strength": strength,
        "direction": direction,
        "is_significant": p_p < 0.05,
        "interpretation": interpretation
    }


def calculate_group_comparisons(
    df: pd.DataFrame,
    group_col: str,
    value_col: str
) -> Dict[str, Any]:
    """
    Performs hypothesis testing across student sub-groups:
    - 2 groups: Independent samples t-test and Mann-Whitney U test (with Cohen's d).
    - >2 groups: One-way ANOVA and Kruskal-Wallis H test.
    """
    sub_df = df[[group_col, value_col]].dropna()
    groups = sub_df[group_col].unique()

    # Calculate summary per group
    group_stats = []
    group_data = []
    for g in groups:
        vals = sub_df[sub_df[group_col] == g][value_col]
        if len(vals) > 0:
            group_data.append(vals)
            group_stats.append({
                "Group": str(g),
                "Count (n)": len(vals),
                "Mean": round(vals.mean(), 2),
                "Median": round(vals.median(), 2),
                "Std Dev": round(vals.std(), 2) if len(vals) > 1 else 0.0,
                "Min": round(vals.min(), 2),
                "Max": round(vals.max(), 2)
            })

    summary_df = pd.DataFrame(group_stats)

    if len(groups) == 2 and len(group_data) == 2 and all(len(d) >= 2 for d in group_data):
        g1, g2 = group_data[0], group_data[1]
        t_stat, t_pval = stats.ttest_ind(g1, g2, equal_var=False)  # Welch's t-test
        u_stat, u_pval = stats.mannwhitneyu(g1, g2, alternative='two-sided')

        # Cohen's d
        n1, n2 = len(g1), len(g2)
        s1, s2 = g1.std(), g2.std()
        s_pooled = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2)) if (n1 + n2 - 2) > 0 else 1.0
        cohens_d = (g1.mean() - g2.mean()) / s_pooled if s_pooled > 0 else 0.0

        interp = (
            f"Comparing {groups[0]} (Mean={g1.mean():.2f}) vs {groups[1]} (Mean={g2.mean():.2f}): "
            f"Welch's t-test t = {t_stat:.2f}, p = {t_pval:.4f}. Cohen's d = {cohens_d:.2f}. "
            f"Mann-Whitney non-parametric test U = {u_stat:.1f}, p = {u_pval:.4f}."
        )

        return {
            "test_type": "Two-Group Comparison (Welch's t-test & Mann-Whitney U)",
            "summary_df": summary_df,
            "stat": round(t_stat, 3),
            "p_value": round(t_pval, 4),
            "u_stat": round(u_stat, 2),
            "u_p_value": round(u_pval, 4),
            "effect_size_d": round(cohens_d, 3),
            "is_significant": t_pval < 0.05,
            "interpretation": interp
        }

    elif len(groups) > 2 and all(len(d) >= 2 for d in group_data):
        f_stat, f_pval = stats.f_oneway(*group_data)
        h_stat, h_pval = stats.kruskal(*group_data)

        interp = (
            f"Comparing {len(groups)} groups on {value_col}: "
            f"One-way ANOVA F = {f_stat:.2f}, p = {f_pval:.4f}. "
            f"Kruskal-Wallis non-parametric H = {h_stat:.2f}, p = {h_pval:.4f}."
        )

        return {
            "test_type": "Multi-Group Comparison (One-Way ANOVA & Kruskal-Wallis)",
            "summary_df": summary_df,
            "stat": round(f_stat, 3),
            "p_value": round(f_pval, 4),
            "h_stat": round(h_stat, 3),
            "h_p_value": round(h_pval, 4),
            "is_significant": f_pval < 0.05,
            "interpretation": interp
        }

    return {
        "test_type": "Descriptive Group Summary",
        "summary_df": summary_df,
        "interpretation": "Insufficient subgroup counts to perform inferential hypothesis testing."
    }
