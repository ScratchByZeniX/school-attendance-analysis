"""
Data Loader Module for Student Attendance & Performance Dashboard
Handles reading CSV and Excel files, loading default datasets,
and providing preliminary structural summaries.
"""

import os
import pandas as pd
import numpy as np
from typing import Optional, Tuple, Dict, Any

DEFAULT_PRIMARY_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "primary_student_survey.csv")
DEFAULT_SECONDARY_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "secondary_student_performance.csv")

# Standard column mappings for Primary Survey for cleaner code handling
PRIMARY_COLUMN_SHORT_NAMES = {
    "Timestamp": "timestamp",
    "Student Name ": "student_name",
    "Student Name": "student_name",
    "1. What is your current class or grade?": "grade_level",
    "2. What is your age?": "age",
    "3. What is your mode of transportation to school?": "transport_mode",
    "4. How many days do you attend school in a typical week?": "days_per_week",
    "5. What is your approximate attendance percentage?": "attendance_band",
    "6. How often are you absent from school?": "absence_frequency",
    "7. What is the main reason for your absence from school?": "absence_reason",
    "8. Do you arrive at school on time regularly?": "punctuality",
    "9. What was your percentage in the last examination?": "exam_score_band",
    "10. How would you rate your overall academic performance?": "academic_rating",
    "11. How many hours do you study at home daily?": "daily_study_hours",
    "12. How often do you complete your homework on time?": "homework_completion",
    "13. How often do you participate in classroom activities?": "class_participation",
    "14. Do you find it difficult to understand lessons after missing school?": "understanding_difficulty_after_absence",
    "15. Do you think regular school attendance improves academic performance?": "perceives_attendance_importance",
    "16. Have you ever received lower marks because you missed classes?": "lower_marks_due_to_absence",
    "17. Do you perform better in subjects when you attend classes regularly?": "performs_better_with_regularity",
    "18. Does missing school affect your ability to prepare for examinations?": "absence_affects_exam_prep",
    "19. What motivates you to attend school regularly?": "attendance_motivation",
    "20. What changes would help you improve your attendance and academic performance?": "student_feedback_suggestions"
}


def load_file(file_or_path: Any) -> Optional[pd.DataFrame]:
    """
    Loads a dataset from an uploaded Streamlit file object or a local file path.
    Supports CSV and Excel (.xlsx, .xls).
    """
    if file_or_path is None:
        return None

    try:
        # Determine name or path
        name = getattr(file_or_path, 'name', str(file_or_path)).lower()

        if name.endswith('.csv'):
            try:
                df = pd.read_csv(file_or_path, encoding='utf-8')
            except UnicodeDecodeError:
                # Fallback to latin-1 encoding if utf-8 fails
                if hasattr(file_or_path, 'seek'):
                    file_or_path.seek(0)
                df = pd.read_csv(file_or_path, encoding='latin1')
            return df
        elif name.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(file_or_path)
            return df
        else:
            # Attempt CSV read as fallback
            try:
                df = pd.read_csv(file_or_path)
                return df
            except Exception:
                return None
    except Exception as e:
        raise ValueError(f"Error loading file: {str(e)}")


def load_default_primary() -> Optional[pd.DataFrame]:
    """Loads the pre-packaged primary student survey dataset."""
    norm_path = os.path.normpath(DEFAULT_PRIMARY_PATH)
    if os.path.exists(norm_path):
        return pd.read_csv(norm_path)
    return None


def load_default_secondary() -> Optional[pd.DataFrame]:
    """Loads the pre-packaged secondary student performance dataset."""
    norm_path = os.path.normpath(DEFAULT_SECONDARY_PATH)
    if os.path.exists(norm_path):
        return pd.read_csv(norm_path)
    return None


def get_dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Extracts structural summary of a DataFrame:
    Shape, column types, missingness, memory footprint.
    """
    if df is None or df.empty:
        return {
            "rows": 0,
            "columns": 0,
            "memory_kb": 0.0,
            "null_cells": 0,
            "null_percentage": 0.0,
            "column_info": pd.DataFrame()
        }

    total_cells = df.shape[0] * df.shape[1]
    null_cells = int(df.isna().sum().sum())
    null_pct = (null_cells / total_cells * 100) if total_cells > 0 else 0.0
    memory_kb = round(df.memory_usage(deep=True).sum() / 1024, 2)

    col_data = []
    for col in df.columns:
        col_type = str(df[col].dtype)
        missing_count = int(df[col].isna().sum())
        missing_pct = round(missing_count / len(df) * 100, 2)
        n_unique = int(df[col].nunique(dropna=True))
        sample_val = str(df[col].dropna().iloc[0]) if n_unique > 0 else "None"
        if len(sample_val) > 40:
            sample_val = sample_val[:37] + "..."

        col_data.append({
            "Column Name": str(col),
            "Data Type": col_type,
            "Missing Count": missing_count,
            "Missing %": missing_pct,
            "Unique Values": n_unique,
            "Sample Value": sample_val
        })

    col_info_df = pd.DataFrame(col_data)

    return {
        "rows": df.shape[0],
        "columns": df.shape[1],
        "memory_kb": memory_kb,
        "null_cells": null_cells,
        "null_percentage": round(null_pct, 2),
        "column_info": col_info_df
    }
