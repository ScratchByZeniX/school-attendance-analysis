"""
Page 2: Upload Datasets
Allows users to upload custom CSV and Excel files for Primary and Secondary datasets,
preview structural properties, and reload default packaged datasets.
"""

import streamlit as st
import pandas as pd
from modules.data_loader import load_file, get_dataset_summary, load_default_primary, load_default_secondary
from modules.data_cleaner import clean_dataset

st.set_page_config(page_title="Upload Datasets - Attendance & Performance", page_icon="📁", layout="wide")

st.title("📁 Upload & Inspect Datasets")
st.markdown("Upload your primary survey responses and public/secondary benchmark dataset, or use the pre-loaded data.")
st.markdown("---")

col_btn1, col_btn2 = st.columns([1, 4])
with col_btn1:
    if st.button("🔄 Reset to Default Datasets", use_container_width=True):
        st.session_state.raw_primary_df = load_default_primary()
        st.session_state.raw_secondary_df = load_default_secondary()
        # Clean with default safe options
        cleaned_p, audit_p = clean_dataset(
            st.session_state.raw_primary_df,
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
        cleaned_s, audit_s = clean_dataset(
            st.session_state.raw_secondary_df,
            options={
                "strip_header_spaces": True,
                "strip_cell_spaces": True,
                "calculate_composite_score": True,
                "drop_exact_duplicates": False
            },
            dataset_type="secondary"
        )
        st.session_state.cleaned_primary_df = cleaned_p
        st.session_state.primary_audit_df = audit_p
        st.session_state.cleaned_secondary_df = cleaned_s
        st.session_state.secondary_audit_df = audit_s
        st.success("Default primary (n=28) and secondary (n=250) datasets reloaded successfully!")

st.markdown("<br>", unsafe_allow_html=True)

tab_p, tab_s = st.tabs(["📝 1. Primary Dataset (Survey Data)", "📊 2. Secondary Dataset (Public Benchmark)"])

# PRIMARY DATASET UPLOAD & INSPECTION
with tab_p:
    st.subheader("Primary Student Survey Data (Google Form / Excel)")
    st.caption("Upload `.csv` or `.xlsx` containing student responses.")

    uploaded_p = st.file_uploader(
        "Choose Primary Dataset file",
        type=["csv", "xlsx", "xls"],
        key="primary_uploader"
    )

    if uploaded_p is not None:
        try:
            df_p = load_file(uploaded_p)
            if df_p is not None and not df_p.empty:
                st.session_state.raw_primary_df = df_p
                # Trigger clean
                cleaned_p, audit_p = clean_dataset(
                    df_p,
                    options={"strip_header_spaces": True, "strip_cell_spaces": True, "standardize_dashes": True},
                    dataset_type="primary"
                )
                st.session_state.cleaned_primary_df = cleaned_p
                st.session_state.primary_audit_df = audit_p
                st.success(f"Uploaded Primary Dataset: {len(df_p)} rows, {len(df_p.columns)} columns.")
            else:
                st.error("Uploaded file could not be parsed or is empty.")
        except Exception as e:
            st.error(f"Error parsing primary dataset: {e}")

    # Inspect current primary dataframe
    curr_p = st.session_state.get("raw_primary_df", None)
    if curr_p is not None:
        summary_p = get_dataset_summary(curr_p)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Rows", summary_p["rows"])
        c2.metric("Total Columns", summary_p["columns"])
        c3.metric("Missing Cells", summary_p["null_cells"], f"{summary_p['null_percentage']}%")
        c4.metric("Memory Footprint", f"{summary_p['memory_kb']} KB")

        st.markdown("#### Data Preview (First 5 Rows)")
        st.dataframe(curr_p.head(5), use_container_width=True)

        st.markdown("#### Schema & Column Inferred Types")
        st.dataframe(summary_p["column_info"], use_container_width=True)
    else:
        st.info("No primary dataset loaded. Upload a file above or click 'Reset to Default Datasets'.")

# SECONDARY DATASET UPLOAD & INSPECTION
with tab_s:
    st.subheader("Secondary Educational Dataset (Public Benchmark)")
    st.caption("Upload `.csv` or `.xlsx` containing continuous examination and attendance metrics.")

    uploaded_s = st.file_uploader(
        "Choose Secondary Dataset file",
        type=["csv", "xlsx", "xls"],
        key="secondary_uploader"
    )

    if uploaded_s is not None:
        try:
            df_s = load_file(uploaded_s)
            if df_s is not None and not df_s.empty:
                st.session_state.raw_secondary_df = df_s
                cleaned_s, audit_s = clean_dataset(
                    df_s,
                    options={"strip_header_spaces": True, "strip_cell_spaces": True, "calculate_composite_score": True},
                    dataset_type="secondary"
                )
                st.session_state.cleaned_secondary_df = cleaned_s
                st.session_state.secondary_audit_df = audit_s
                st.success(f"Uploaded Secondary Dataset: {len(df_s)} rows, {len(df_s.columns)} columns.")
            else:
                st.error("Uploaded file could not be parsed or is empty.")
        except Exception as e:
            st.error(f"Error parsing secondary dataset: {e}")

    # Inspect current secondary dataframe
    curr_s = st.session_state.get("raw_secondary_df", None)
    if curr_s is not None:
        summary_s = get_dataset_summary(curr_s)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Rows", summary_s["rows"])
        c2.metric("Total Columns", summary_s["columns"])
        c3.metric("Missing Cells", summary_s["null_cells"], f"{summary_s['null_percentage']}%")
        c4.metric("Memory Footprint", f"{summary_s['memory_kb']} KB")

        st.markdown("#### Data Preview (First 5 Rows)")
        st.dataframe(curr_s.head(5), use_container_width=True)

        st.markdown("#### Schema & Column Inferred Types")
        st.dataframe(summary_s["column_info"], use_container_width=True)
    else:
        st.info("No secondary dataset loaded. Upload a file above or click 'Reset to Default Datasets'.")
