"""
Automated Test Suite for Student Attendance & Performance Dashboard
Validates data ingestion, cleaning, statistics, comparative engine,
machine learning pipelines, and export facilities.
"""

import os
import sys
import unittest
import pandas as pd
import numpy as np

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules.data_loader import (
    load_default_primary,
    load_default_secondary,
    get_dataset_summary
)
from modules.data_cleaner import (
    audit_dataset,
    clean_dataset
)
from modules.statistics_engine import (
    calculate_numerical_summary,
    calculate_categorical_summary,
    calculate_crosstab_analysis,
    calculate_attendance_performance_correlation,
    calculate_group_comparisons
)
from modules.comparative_analysis import (
    detect_default_mappings,
    align_secondary_attendance_to_bands,
    align_secondary_scores_to_bands,
    build_categorical_comparison
)
from modules.ml_pipeline import (
    run_regression_pipeline,
    run_classification_pipeline,
    validate_data_for_ml
)
from modules.report_generator import (
    generate_comprehensive_report,
    create_project_zip_archive_bytes
)


class TestAttendanceDashboard(unittest.TestCase):

    def setUp(self):
        self.raw_primary = load_default_primary()
        self.raw_secondary = load_default_secondary()

    def test_01_data_loading(self):
        """Verifies default datasets load correctly with expected shape."""
        self.assertIsNotNone(self.raw_primary, "Primary dataset failed to load.")
        self.assertIsNotNone(self.raw_secondary, "Secondary dataset failed to load.")
        self.assertEqual(len(self.raw_primary), 28, "Primary dataset should have 28 records.")
        self.assertEqual(len(self.raw_secondary), 250, "Secondary dataset should have 250 records.")
        self.assertEqual(len(self.raw_secondary.columns), 9, "Secondary dataset should have 9 raw columns.")

    def test_02_data_cleaning_and_anomalies(self):
        """Verifies anomaly detection and cleaning in primary survey data."""
        audit_p = audit_dataset(self.raw_primary, dataset_type="primary")
        self.assertFalse(audit_p["is_empty"])
        # Should detect non-numeric age ('Sigma male')
        has_age_anom = any("age" in a["column"].lower() for a in audit_p["anomalies"])
        self.assertTrue(has_age_anom, "Audit should detect non-numeric age anomaly.")

        # Clean primary
        cleaned_p, audit_log_p = clean_dataset(
            self.raw_primary,
            options={
                "strip_header_spaces": True,
                "strip_cell_spaces": True,
                "standardize_dashes": True,
                "coerce_numeric_age": True,
                "age_impute_method": "median",
                "label_blank_names": True,
                "drop_exact_duplicates": False
            },
            dataset_type="primary"
        )
        # Check age column is now numeric
        age_col = [c for c in cleaned_p.columns if "age" in c.lower()][0]
        self.assertTrue(pd.api.types.is_numeric_dtype(cleaned_p[age_col]), "Age column should be numeric after cleaning.")
        self.assertEqual(len(cleaned_p), 28, "Cleaning must never silently drop valid rows.")

        # Clean secondary
        cleaned_s, audit_log_s = clean_dataset(
            self.raw_secondary,
            options={"calculate_composite_score": True},
            dataset_type="secondary"
        )
        self.assertIn("composite_score", cleaned_s.columns, "Secondary should contain derived composite_score.")
        self.assertEqual(len(cleaned_s), 250)

    def test_03_statistics_calculations(self):
        """Verifies statistical summaries and tests execute properly."""
        cleaned_s, _ = clean_dataset(self.raw_secondary, options={"calculate_composite_score": True}, dataset_type="secondary")
        num_stats = calculate_numerical_summary(cleaned_s, exclude_cols=["student_id"])
        self.assertFalse(num_stats.empty)
        self.assertIn("Mean", num_stats.columns)
        self.assertIn("IQR", num_stats.columns)

        # Correlation
        corr = calculate_attendance_performance_correlation(cleaned_s, "attendance_percent", "composite_score")
        self.assertIn("pearson_r", corr)
        self.assertIn("spearman_rho", corr)
        self.assertEqual(corr["n"], 250)

        # Hypothesis test (Gender t-test)
        g_comp = calculate_group_comparisons(cleaned_s, "gender", "composite_score")
        self.assertIn("stat", g_comp)
        self.assertIn("p_value", g_comp)

    def test_04_comparative_alignment(self):
        """Verifies cross-dataset column mapping and ordinal binning."""
        cleaned_p, _ = clean_dataset(self.raw_primary, options={"standardize_dashes": True}, dataset_type="primary")
        cleaned_s, _ = clean_dataset(self.raw_secondary, options={"calculate_composite_score": True}, dataset_type="secondary")

        # Bin secondary continuous attendance into bands
        s_att_binned = align_secondary_attendance_to_bands(cleaned_s["attendance_percent"])
        self.assertEqual(len(s_att_binned), 250)
        self.assertTrue(set(s_att_binned.unique()).issubset({"Below 60%", "60-74%", "75-84%", "85-94%", "95-100%"}))

        # Build comparison
        p_att_col = [c for c in cleaned_p.columns if "approximate attendance" in c.lower()][0]
        comp_df, plot_df = build_categorical_comparison(cleaned_p[p_att_col], s_att_binned)
        self.assertFalse(comp_df.empty)
        self.assertIn("Primary %", comp_df.columns)
        self.assertIn("Secondary %", comp_df.columns)

    def test_05_machine_learning_pipeline(self):
        """Verifies leakage-free regression and classification execution."""
        cleaned_s, _ = clean_dataset(self.raw_secondary, options={"calculate_composite_score": True}, dataset_type="secondary")

        # Regression
        reg_res = run_regression_pipeline(
            df=cleaned_s,
            target_col="composite_score",
            feature_cols=["attendance_percent", "gender", "grade_level", "study_group", "extra_curricular"],
            model_name="Linear Regression",
            test_size=0.2,
            random_state=42
        )
        self.assertIn("r2", reg_res)
        self.assertIn("mae", reg_res)
        self.assertIn("rmse", reg_res)
        self.assertEqual(reg_res["n_train"] + reg_res["n_test"], 250)

        # Classification
        cleaned_s["performance_tier"] = pd.cut(
            cleaned_s["composite_score"],
            bins=[0, 60, 75, 100],
            labels=["Low", "Medium", "High"]
        ).astype(str)

        clf_res = run_classification_pipeline(
            df=cleaned_s,
            target_col="performance_tier",
            feature_cols=["attendance_percent", "gender", "grade_level", "study_group"],
            model_name="Logistic Regression",
            test_size=0.2,
            random_state=42
        )
        self.assertIn("accuracy", clf_res)
        self.assertIn("f1_score", clf_res)

    def test_06_reports_and_zip_export(self):
        """Verifies comprehensive markdown report and ZIP creation."""
        cleaned_p, _ = clean_dataset(self.raw_primary, options={}, dataset_type="primary")
        cleaned_s, _ = clean_dataset(self.raw_secondary, options={"calculate_composite_score": True}, dataset_type="secondary")

        rep_text = generate_comprehensive_report(primary_df=cleaned_p, secondary_df=cleaned_s)
        self.assertIn("Attendance & Performance Pattern Analysis in Schools", rep_text)
        self.assertIn("Executive Summary", rep_text)

        # Zip creation
        proj_root = os.path.dirname(os.path.abspath(__file__))
        zip_bytes = create_project_zip_archive_bytes(proj_root)
        self.assertGreater(len(zip_bytes), 1000, "ZIP buffer should contain compressed project files.")


if __name__ == "__main__":
    unittest.main()
