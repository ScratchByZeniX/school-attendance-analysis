"""
Data Cleaner and Quality Auditing Module
Provides comprehensive data quality diagnostics, anomaly detection,
user-controlled cleaning transformations, and detailed audit trails.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, List


def audit_dataset(df: pd.DataFrame, dataset_type: str = "primary") -> Dict[str, Any]:
    """
    Performs deep quality auditing on a dataset without modifying it.
    Returns diagnostic dictionaries for missing values, duplicates,
    anomalies, and potential outliers.
    """
    if df is None or df.empty:
        return {"is_empty": True}

    audit = {
        "is_empty": False,
        "row_count": len(df),
        "col_count": len(df.columns),
        "missing_summary": [],
        "duplicate_summary": {},
        "anomalies": [],
        "outliers": [],
        "whitespace_issues": []
    }

    # 1. Missing Values Analysis
    for col in df.columns:
        null_count = int(df[col].isna().sum())
        if null_count > 0:
            is_name_col = "name" in str(col).lower()
            audit["missing_summary"].append({
                "column": col,
                "null_count": null_count,
                "null_pct": round(null_count / len(df) * 100, 2),
                "is_name_field": is_name_col,
                "note": "Anonymous responses permitted in survey." if is_name_col else "Unanswered survey question / missing entry."
            })

    # 2. Duplicate Records Analysis
    exact_dups = int(df.duplicated().sum())
    audit["duplicate_summary"]["exact_duplicates"] = exact_dups

    # Check for name-level duplicates if student name column exists
    name_cols = [c for c in df.columns if "name" in str(c).lower()]
    if name_cols:
        name_col = name_cols[0]
        # Blank or NaN names
        blank_names = int(df[name_col].isna().sum() + (df[name_col].astype(str).str.strip() == "").sum())
        audit["duplicate_summary"]["blank_names"] = blank_names

        # Non-blank duplicate names
        non_blank_names = df[name_col].dropna().loc[lambda s: s.astype(str).str.strip() != ""]
        name_counts = non_blank_names.value_counts()
        repeated_names = name_counts[name_counts > 1].to_dict()
        audit["duplicate_summary"]["repeated_named_students"] = repeated_names
    else:
        audit["duplicate_summary"]["blank_names"] = 0
        audit["duplicate_summary"]["repeated_named_students"] = {}

    # Check for student_id duplicates if id column exists
    id_cols = [c for c in df.columns if "id" in str(c).lower()]
    if id_cols:
        id_col = id_cols[0]
        id_dups = int(df[id_col].duplicated().sum())
        audit["duplicate_summary"]["id_duplicates"] = id_dups
    else:
        audit["duplicate_summary"]["id_duplicates"] = 0

    # 3. Anomaly and Invalid Value Detection
    # Primary Survey specific checks
    if dataset_type == "primary":
        # Check age column for non-numeric values
        age_cols = [c for c in df.columns if "age" in str(c).lower()]
        for col in age_cols:
            non_numeric_entries = []
            for val in df[col].dropna():
                str_v = str(val).strip()
                try:
                    float(str_v)
                except ValueError:
                    non_numeric_entries.append(str_v)
            if non_numeric_entries:
                audit["anomalies"].append({
                    "column": col,
                    "issue_type": "Invalid Non-Numeric Value in Age",
                    "affected_values": list(set(non_numeric_entries)),
                    "count": len(non_numeric_entries),
                    "description": f"Detected non-numeric strings such as {list(set(non_numeric_entries))} in a numeric age column."
                })

        # Check for unicode en-dashes / em-dashes
        for col in df.select_dtypes(include=['object']):
            dash_count = df[col].astype(str).apply(lambda x: '–' in x or '—' in x).sum()
            if dash_count > 0:
                audit["anomalies"].append({
                    "column": col,
                    "issue_type": "Unicode Dash in Range String",
                    "count": int(dash_count),
                    "description": f"Contains en-dash or em-dash (e.g., '75–84%') instead of standard ASCII hyphen."
                })

    elif dataset_type == "secondary":
        # Score boundary checks
        score_cols = [c for c in df.columns if "score" in str(c).lower() or "percent" in str(c).lower()]
        for col in score_cols:
            if pd.api.types.is_numeric_dtype(df[col]):
                out_of_bounds = df[(df[col] < 0) | (df[col] > 100)]
                if not out_of_bounds.empty:
                    audit["anomalies"].append({
                        "column": col,
                        "issue_type": "Score / Percent Out of Bounds [0, 100]",
                        "count": len(out_of_bounds),
                        "description": f"Found {len(out_of_bounds)} values outside valid [0, 100] percentage bounds."
                    })

    # 4. Outlier Analysis (IQR Method for numeric columns)
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        series = df[col].dropna()
        if len(series) >= 10:
            q25 = series.quantile(0.25)
            q75 = series.quantile(0.75)
            iqr = q75 - q25
            lower_bound = q25 - 1.5 * iqr
            upper_bound = q75 + 1.5 * iqr
            outlier_series = series[(series < lower_bound) | (series > upper_bound)]
            if len(outlier_series) > 0:
                audit["outliers"].append({
                    "column": col,
                    "count": len(outlier_series),
                    "lower_bound": round(lower_bound, 2),
                    "upper_bound": round(upper_bound, 2),
                    "outlier_samples": [round(float(v), 2) for v in outlier_series.head(5).tolist()]
                })

    # 5. Trailing whitespace detection in strings and headers
    header_spaces = [c for c in df.columns if str(c) != str(c).strip()]
    if header_spaces:
        audit["whitespace_issues"].append({
            "type": "Column Headers with Trailing Spaces",
            "items": header_spaces
        })

    for col in df.select_dtypes(include=['object']):
        trailing_count = df[col].dropna().astype(str).apply(lambda x: x != x.strip()).sum()
        if trailing_count > 0:
            audit["whitespace_issues"].append({
                "type": f"Column '{col}' cell values with whitespace",
                "count": int(trailing_count)
            })

    return audit


def clean_dataset(
    df: pd.DataFrame,
    options: Dict[str, Any],
    dataset_type: str = "primary"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Applies user-selected cleaning operations non-destructively,
    returning a clean copy of the DataFrame along with an Audit Log.
    """
    if df is None or df.empty:
        return df, pd.DataFrame()

    cleaned_df = df.copy()
    audit_records: List[Dict[str, Any]] = []

    # 1. Clean Column Headers
    if options.get("strip_header_spaces", True):
        old_cols = list(cleaned_df.columns)
        new_cols = [str(c).strip() for c in old_cols]
        renamed_count = sum(1 for o, n in zip(old_cols, new_cols) if o != n)
        if renamed_count > 0:
            cleaned_df.columns = new_cols
            audit_records.append({
                "Step": "Strip Header Whitespace",
                "Description": "Removed leading and trailing whitespace from column header names.",
                "Elements Affected": renamed_count,
                "Example Before": [o for o, n in zip(old_cols, new_cols) if o != n][0],
                "Example After": [n for o, n in zip(old_cols, new_cols) if o != n][0]
            })

    # 2. Clean String Cell Values Whitespace
    if options.get("strip_cell_spaces", True):
        affected_cells = 0
        for col in cleaned_df.select_dtypes(include=['object']).columns:
            mask = cleaned_df[col].dropna().astype(str).apply(lambda x: x != x.strip())
            cnt = int(mask.sum())
            if cnt > 0:
                affected_cells += cnt
                cleaned_df[col] = cleaned_df[col].apply(lambda x: x.strip() if isinstance(x, str) else x)

        if affected_cells > 0:
            audit_records.append({
                "Step": "Strip Cell Whitespace",
                "Description": "Trimmed leading/trailing whitespaces and newline characters across text fields.",
                "Elements Affected": affected_cells,
                "Example Before": "Learning \\n",
                "Example After": "Learning"
            })

    # 3. Standardize Unicode Dashes
    if options.get("standardize_dashes", True):
        affected_dash_cells = 0
        for col in cleaned_df.select_dtypes(include=['object']).columns:
            dash_mask = cleaned_df[col].dropna().astype(str).apply(lambda x: '–' in x or '—' in x)
            cnt = int(dash_mask.sum())
            if cnt > 0:
                affected_dash_cells += cnt
                cleaned_df[col] = cleaned_df[col].apply(
                    lambda x: x.replace('–', '-').replace('—', '-') if isinstance(x, str) else x
                )

        if affected_dash_cells > 0:
            audit_records.append({
                "Step": "Standardize Unicode Dashes",
                "Description": "Replaced typographic en-dashes (–) and em-dashes (—) with standard ASCII hyphens (-).",
                "Elements Affected": affected_dash_cells,
                "Example Before": "75–84%",
                "Example After": "75-84%"
            })

    # 4. Handle Invalid Age Entries (Primary Survey)
    if dataset_type == "primary" and options.get("coerce_numeric_age", True):
        age_cols = [c for c in cleaned_df.columns if "age" in str(c).lower()]
        for col in age_cols:
            orig_series = cleaned_df[col].copy()
            # Coerce to numeric
            numeric_age = pd.to_numeric(cleaned_df[col], errors='coerce')
            invalid_mask = orig_series.notna() & numeric_age.isna()
            invalid_count = int(invalid_mask.sum())
            if invalid_count > 0:
                invalid_examples = orig_series[invalid_mask].tolist()
                impute_method = options.get("age_impute_method", "median")
                if impute_method == "median":
                    fill_val = numeric_age.median()
                    cleaned_df[col] = numeric_age.fillna(fill_val)
                    action_msg = f"Coerced non-numeric values ({invalid_examples}) to NaN and imputed with sample median ({fill_val})."
                elif impute_method == "nan":
                    cleaned_df[col] = numeric_age
                    action_msg = f"Coerced non-numeric values ({invalid_examples}) to NaN (preserved missing)."
                else:
                    cleaned_df[col] = numeric_age
                    action_msg = f"Coerced non-numeric values to NaN."

                audit_records.append({
                    "Step": "Clean Anomaly in Age",
                    "Description": action_msg,
                    "Elements Affected": invalid_count,
                    "Example Before": str(invalid_examples[0]),
                    "Example After": str(cleaned_df[col].loc[invalid_mask].iloc[0])
                })

    # 5. Fill Empty Student Names explicitly (if selected)
    if options.get("label_blank_names", True):
        name_cols = [c for c in cleaned_df.columns if "name" in str(c).lower()]
        if name_cols:
            name_col = name_cols[0]
            blank_mask = cleaned_df[name_col].isna() | (cleaned_df[name_col].astype(str).str.strip() == "")
            blank_count = int(blank_mask.sum())
            if blank_count > 0:
                cleaned_df[name_col] = cleaned_df[name_col].fillna("Anonymous Student")
                cleaned_df.loc[cleaned_df[name_col].astype(str).str.strip() == "", name_col] = "Anonymous Student"
                audit_records.append({
                    "Step": "Label Blank Student Names",
                    "Description": "Explicitly labelled blank/unfilled student names as 'Anonymous Student' (never deleted).",
                    "Elements Affected": blank_count,
                    "Example Before": "[Empty / NaN]",
                    "Example After": "Anonymous Student"
                })

    # 6. Secondary Dataset: Composite Performance Metric
    if dataset_type == "secondary" and options.get("calculate_composite_score", True):
        score_cols = [c for c in ["math_score", "science_score", "english_score"] if c in cleaned_df.columns]
        if len(score_cols) == 3:
            cleaned_df["composite_score"] = cleaned_df[score_cols].mean(axis=1).round(2)
            audit_records.append({
                "Step": "Derive Composite Academic Score",
                "Description": "Calculated unweighted average of Math, Science, and English examination scores.",
                "Elements Affected": len(cleaned_df),
                "Example Before": f"Math={cleaned_df['math_score'].iloc[0]}, Sci={cleaned_df['science_score'].iloc[0]}",
                "Example After": f"composite_score={cleaned_df['composite_score'].iloc[0]}"
            })

    # 7. Remove Exact Duplicate Rows (Only if user explicitly requests)
    if options.get("drop_exact_duplicates", False):
        before_rows = len(cleaned_df)
        cleaned_df = cleaned_df.drop_duplicates()
        dropped = before_rows - len(cleaned_df)
        if dropped > 0:
            audit_records.append({
                "Step": "Deduplicate Exact Rows",
                "Description": "Removed perfectly identical duplicate records across all columns.",
                "Elements Affected": dropped,
                "Example Before": f"{before_rows} rows",
                "Example After": f"{len(cleaned_df)} rows"
            })

    audit_df = pd.DataFrame(audit_records)
    if audit_df.empty:
        audit_df = pd.DataFrame([{
            "Step": "Inspection Only",
            "Description": "Data inspected. No modifications applied or needed.",
            "Elements Affected": 0,
            "Example Before": "N/A",
            "Example After": "N/A"
        }])

    return cleaned_df, audit_df
