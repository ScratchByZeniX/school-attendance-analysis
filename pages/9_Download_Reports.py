"""
Page 9: Reports and Export Downloads
Provides one-click downloads for cleaned CSVs, statistical summary tables,
the complete academic Markdown report, and a downloadable project ZIP archive.
"""

import os
import streamlit as st
import pandas as pd

from modules.report_generator import (
    dataframe_to_csv_bytes,
    generate_comprehensive_report,
    create_project_zip_archive_bytes
)
from modules.statistics_engine import (
    calculate_numerical_summary,
    calculate_attendance_performance_correlation
)

st.set_page_config(page_title="Download Reports & Datasets", page_icon="📥", layout="wide")

st.title("📥 Export Data, Statistical Tables & Reports")
st.markdown("Download cleaned data files, generated statistical tables, academic reports, and the complete source code archive.")
st.markdown("---")

df_p = st.session_state.get("cleaned_primary_df", None)
df_s = st.session_state.get("cleaned_secondary_df", None)

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# 1. ZIP ARCHIVE DOWNLOAD
st.subheader("📦 1. Download Complete Project ZIP Archive")
st.write("Download the entire runnable project including `app.py`, all page scripts, supporting modules, sample datasets, `requirements.txt`, and documentation.")

try:
    zip_bytes = create_project_zip_archive_bytes(project_root)
    st.download_button(
        label="⬇️ Download Complete Project (.zip)",
        data=zip_bytes,
        file_name="student_attendance_analysis_project.zip",
        mime="application/zip",
        use_container_width=True
    )
except Exception as e:
    st.error(f"Error packaging project archive: {e}")

st.markdown("---")

# 2. ACADEMIC REPORT DOWNLOAD
st.subheader("📄 2. Academic Project Analysis Report")
st.caption("Auto-generated comprehensive analytical report formatted in Markdown.")

# Gather statistical metrics for report generator
corr_dict = None
if df_s is not None and "attendance_percent" in df_s.columns and "composite_score" in df_s.columns:
    corr_dict = calculate_attendance_performance_correlation(df_s, "attendance_percent", "composite_score")

full_report_text = generate_comprehensive_report(
    primary_df=df_p,
    secondary_df=df_s,
    correlation_results=corr_dict,
    ml_results=st.session_state.get("last_ml_results", None)
)

col_rep1, col_rep2 = st.columns([1, 4])
with col_rep1:
    st.download_button(
        label="⬇️ Download Report (.md)",
        data=full_report_text.encode("utf-8"),
        file_name="attendance_performance_project_report.md",
        mime="text/markdown",
        use_container_width=True
    )

with st.expander("👁️ Preview Academic Project Report"):
    st.markdown(full_report_text)

st.markdown("---")

# 3. CLEANED DATASETS AND STATISTICAL TABLES
st.subheader("📊 3. Download Cleaned Datasets & Statistical Tables (CSV)")

col_d1, col_d2 = st.columns(2)

with col_d1:
    st.markdown("#### Primary Survey Exports")
    if df_p is not None:
        p_csv = dataframe_to_csv_bytes(df_p)
        st.download_button(
            label="⬇️ Download Cleaned Primary Dataset (CSV)",
            data=p_csv,
            file_name="cleaned_primary_student_survey.csv",
            mime="text/csv",
            use_container_width=True
        )

        p_num = calculate_numerical_summary(df_p)
        if not p_num.empty:
            p_num_csv = dataframe_to_csv_bytes(p_num)
            st.download_button(
                label="⬇️ Download Primary Numerical Statistics (CSV)",
                data=p_num_csv,
                file_name="primary_numerical_statistics.csv",
                mime="text/csv",
                use_container_width=True
            )
    else:
        st.info("Primary dataset not available.")

with col_d2:
    st.markdown("#### Secondary Benchmark Exports")
    if df_s is not None:
        s_csv = dataframe_to_csv_bytes(df_s)
        st.download_button(
            label="⬇️ Download Cleaned Secondary Dataset (CSV)",
            data=s_csv,
            file_name="cleaned_secondary_student_performance.csv",
            mime="text/csv",
            use_container_width=True
        )

        s_num = calculate_numerical_summary(df_s, exclude_cols=["student_id"])
        if not s_num.empty:
            s_num_csv = dataframe_to_csv_bytes(s_num)
            st.download_button(
                label="⬇️ Download Secondary Numerical Statistics (CSV)",
                data=s_num_csv,
                file_name="secondary_numerical_statistics.csv",
                mime="text/csv",
                use_container_width=True
            )
    else:
        st.info("Secondary dataset not available.")
