"""
Page 3: Data Quality and Cleaning
Interactive data audit, anomaly diagnostics, user-controlled cleaning toggles,
and detailed before-and-after audit trail.
"""

import streamlit as st
import pandas as pd
from modules.data_cleaner import audit_dataset, clean_dataset

st.set_page_config(page_title="Data Quality & Cleaning", page_icon="🧹", layout="wide")

st.title("🧹 Data Quality Diagnostics & User-Guided Cleaning")
st.markdown("Inspect data anomalies, review quality audits, and configure transparent cleaning operations.")
st.markdown("---")

tab_clean_p, tab_clean_s = st.tabs(["📝 Primary Survey Data Audit & Cleaning", "📊 Secondary Benchmark Audit & Cleaning"])

# ----------------- PRIMARY DATASET CLEANING -----------------
with tab_clean_p:
    raw_p = st.session_state.get("raw_primary_df", None)
    if raw_p is None:
        st.warning("Please upload or load the Primary Dataset in the Upload page.")
    else:
        st.subheader("1. Primary Survey Quality Diagnostic Audit")
        audit_p = audit_dataset(raw_p, dataset_type="primary")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Observed Rows", audit_p["row_count"])
        k2.metric("Exact Duplicate Rows", audit_p["duplicate_summary"].get("exact_duplicates", 0))
        blank_n = audit_p["duplicate_summary"].get("blank_names", 0)
        k3.metric("Blank Student Names", blank_n, help="Google Forms allows anonymous submissions. These are NOT duplicate students.")
        k4.metric("Anomalies Detected", len(audit_p["anomalies"]))

        st.info("🛡️ **Data Ethics Guardrail:** Blank student names reflect voluntary anonymity. "
                "The application preserves all responses and never treats blank names as duplicate records.")

        if audit_p["anomalies"]:
            st.markdown("#### ⚠️ Anomalies & Invalid Entries Detected")
            for anom in audit_p["anomalies"]:
                with st.expander(f"⚠️ {anom['issue_type']} in column `{anom['column']}`"):
                    st.write(anom["description"])
                    if "affected_values" in anom:
                        st.code(f"Affected values: {anom['affected_values']}")

        if audit_p["missing_summary"]:
            st.markdown("#### ❓ Missing Values Breakdown")
            st.dataframe(pd.DataFrame(audit_p["missing_summary"]), use_container_width=True)

        st.markdown("---")
        st.subheader("2. Configure Transparent Cleaning Operations")
        st.caption("Select desired cleaning operations. No modification occurs without your explicit toggle.")

        with st.form("primary_clean_form"):
            c1, c2 = st.columns(2)
            with c1:
                opt_headers = st.checkbox("Strip leading/trailing whitespace from column headers", value=True)
                opt_cells = st.checkbox("Strip whitespace & trailing newlines from cell text", value=True)
                opt_dashes = st.checkbox("Standardize Unicode en-dashes (–) and em-dashes (—) to hyphens (-)", value=True)
            with c2:
                opt_age = st.checkbox("Coerce invalid non-numeric age strings (e.g. 'Sigma male') to numeric", value=True)
                age_impute = st.selectbox(
                    "Method for handling coerced invalid age values",
                    ["median", "nan"],
                    index=0,
                    help="Fill coerced NaN with sample median age, or keep as NaN."
                )
                opt_label_names = st.checkbox("Label blank names explicitly as 'Anonymous Student' (never drops row)", value=True)
                opt_exact_dups = st.checkbox("Drop 100% identical duplicate rows across all fields", value=False)

            apply_p = st.form_submit_button("⚡ Apply Cleaning Operations to Primary Dataset")

        if apply_p:
            cleaned_p, audit_p_df = clean_dataset(
                raw_p,
                options={
                    "strip_header_spaces": opt_headers,
                    "strip_cell_spaces": opt_cells,
                    "standardize_dashes": opt_dashes,
                    "coerce_numeric_age": opt_age,
                    "age_impute_method": age_impute,
                    "label_blank_names": opt_label_names,
                    "drop_exact_duplicates": opt_exact_dups
                },
                dataset_type="primary"
            )
            st.session_state.cleaned_primary_df = cleaned_p
            st.session_state.primary_audit_df = audit_p_df
            st.success("Primary dataset cleaned successfully!")

        st.markdown("#### 📋 Cleaning Audit Log (Transformations Applied)")
        if "primary_audit_df" in st.session_state and st.session_state.primary_audit_df is not None:
            st.dataframe(st.session_state.primary_audit_df, use_container_width=True)

        if "cleaned_primary_df" in st.session_state and st.session_state.cleaned_primary_df is not None:
            with st.expander("👁️ View Cleaned Primary Dataset Preview"):
                st.dataframe(st.session_state.cleaned_primary_df.head(10), use_container_width=True)


# ----------------- SECONDARY DATASET CLEANING -----------------
with tab_clean_s:
    raw_s = st.session_state.get("raw_secondary_df", None)
    if raw_s is None:
        st.warning("Please upload or load the Secondary Dataset in the Upload page.")
    else:
        st.subheader("1. Secondary Benchmark Quality Diagnostic Audit")
        audit_s = audit_dataset(raw_s, dataset_type="secondary")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Observed Records", audit_s["row_count"])
        k2.metric("Exact Duplicate Rows", audit_s["duplicate_summary"].get("exact_duplicates", 0))
        k3.metric("Outliers (IQR Method)", len(audit_s["outliers"]))
        k4.metric("Anomalies Detected", len(audit_s["anomalies"]))

        if audit_s["outliers"]:
            st.markdown("#### 📊 Numerical Outliers Detected (IQR 1.5× Rule)")
            st.dataframe(pd.DataFrame(audit_s["outliers"]), use_container_width=True)

        st.markdown("---")
        st.subheader("2. Configure Secondary Cleaning Operations")

        with st.form("secondary_clean_form"):
            s_c1, s_c2 = st.columns(2)
            with s_c1:
                opt_s_headers = st.checkbox("Strip leading/trailing whitespace from column headers", value=True, key="s_head")
                opt_s_cells = st.checkbox("Strip cell whitespace", value=True, key="s_cell")
            with s_c2:
                opt_composite = st.checkbox("Calculate unweighted composite examination score (mean of Math, Science, English)", value=True)
                opt_s_exact_dups = st.checkbox("Drop exact duplicate rows", value=False, key="s_dup")

            apply_s = st.form_submit_button("⚡ Apply Cleaning Operations to Secondary Dataset")

        if apply_s:
            cleaned_s, audit_s_df = clean_dataset(
                raw_s,
                options={
                    "strip_header_spaces": opt_s_headers,
                    "strip_cell_spaces": opt_s_cells,
                    "calculate_composite_score": opt_composite,
                    "drop_exact_duplicates": opt_s_exact_dups
                },
                dataset_type="secondary"
            )
            st.session_state.cleaned_secondary_df = cleaned_s
            st.session_state.secondary_audit_df = audit_s_df
            st.success("Secondary dataset cleaned successfully!")

        st.markdown("#### 📋 Cleaning Audit Log (Transformations Applied)")
        if "secondary_audit_df" in st.session_state and st.session_state.secondary_audit_df is not None:
            st.dataframe(st.session_state.secondary_audit_df, use_container_width=True)

        if "cleaned_secondary_df" in st.session_state and st.session_state.cleaned_secondary_df is not None:
            with st.expander("👁️ View Cleaned Secondary Dataset Preview"):
                st.dataframe(st.session_state.cleaned_secondary_df.head(10), use_container_width=True)
