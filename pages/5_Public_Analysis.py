"""
Page 5: Public / Secondary Dataset Analysis
Statistical evaluation of the secondary educational benchmark dataset (n=250),
including subject comparisons, continuous attendance correlations, subgroup hypothesis testing, and heatmaps.
"""

import streamlit as st
import pandas as pd
import numpy as np

from modules.statistics_engine import (
    calculate_numerical_summary,
    calculate_categorical_summary,
    calculate_correlations,
    calculate_attendance_performance_correlation,
    calculate_group_comparisons
)
from modules.visualization import (
    plot_distribution,
    plot_scatter_with_trendline,
    plot_subject_boxplots,
    plot_group_breakdown_bars,
    plot_correlation_heatmap
)

st.set_page_config(page_title="Public Benchmark Analysis", page_icon="📊", layout="wide")

st.title("📊 Secondary Educational Benchmark Analysis")
st.markdown("Quantitative exploration of standardized student examination records ($n=250$) across Math, Science, English, and continuous attendance percentages.")
st.markdown("---")

df_s = st.session_state.get("cleaned_secondary_df", None)

if df_s is None:
    st.warning("Please upload or load the Secondary Dataset in the Upload page.")
    st.stop()

# Interactive sidebar filters
with st.sidebar:
    st.header("🔍 Secondary Dataset Filters")
    # Grade filter
    grade_opts = ["All"] + sorted(df_s["grade_level"].dropna().unique().tolist()) if "grade_level" in df_s.columns else ["All"]
    sel_grade = st.selectbox("Filter by Grade", grade_opts)

    # Gender filter
    gender_opts = ["All"] + sorted(df_s["gender"].dropna().unique().tolist()) if "gender" in df_s.columns else ["All"]
    sel_gender = st.selectbox("Filter by Gender", gender_opts)

    # Extra-curricular filter
    extra_opts = ["All"] + sorted(df_s["extra_curricular"].dropna().unique().tolist()) if "extra_curricular" in df_s.columns else ["All"]
    sel_extra = st.selectbox("Filter by Extracurricular Activity", extra_opts)

filtered_s = df_s.copy()
if sel_grade != "All" and "grade_level" in filtered_s.columns:
    filtered_s = filtered_s[filtered_s["grade_level"] == sel_grade]
if sel_gender != "All" and "gender" in filtered_s.columns:
    filtered_s = filtered_s[filtered_s["gender"] == sel_gender]
if sel_extra != "All" and "extra_curricular" in filtered_s.columns:
    filtered_s = filtered_s[filtered_s["extra_curricular"] == sel_extra]

# Metric KPI cards
c1, c2, c3, c4 = st.columns(4)
c1.metric("Cohort Size (n)", len(filtered_s), f"of {len(df_s)} total")
if "attendance_percent" in filtered_s.columns:
    c2.metric("Mean Attendance", f"{filtered_s['attendance_percent'].mean():.2f}%")
if "composite_score" in filtered_s.columns:
    c3.metric("Mean Composite Score", f"{filtered_s['composite_score'].mean():.2f} pts")
elif "math_score" in filtered_s.columns:
    c3.metric("Mean Math Score", f"{filtered_s['math_score'].mean():.2f} pts")
if "science_score" in filtered_s.columns:
    c4.metric("Mean Science Score", f"{filtered_s['science_score'].mean():.2f} pts")

st.markdown("<br>", unsafe_allow_html=True)

# Tabs
tab_num, tab_subj, tab_corr, tab_groups = st.tabs([
    "📈 Numerical Summary & Distributions",
    "📚 Subject Comparisons",
    "🔗 Attendance vs Performance Correlation",
    "👥 Subgroup Disparity Analysis (t-test / ANOVA)"
])

# 1. NUMERICAL SUMMARY & DISTRIBUTIONS
with tab_num:
    st.subheader("Descriptive Summary of Continuous Variables")
    st.caption("Includes Mean, Median, Mode, Variance, Standard Deviation, Min, Max, Range, IQR, and Skewness.")
    num_summary = calculate_numerical_summary(filtered_s, exclude_cols=["student_id"])
    st.dataframe(num_summary, use_container_width=True)

    st.markdown("#### Univariate Continuous Distributions")
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        if "attendance_percent" in filtered_s.columns:
            fig_att = plot_distribution(filtered_s, "attendance_percent", title="Continuous Attendance Percentage Distribution", color="#2563EB")
            st.plotly_chart(fig_att, use_container_width=True)
    with col_d2:
        target_score = "composite_score" if "composite_score" in filtered_s.columns else "math_score"
        fig_score = plot_distribution(filtered_s, target_score, title=f"Score Distribution ({target_score})", color="#10B981")
        st.plotly_chart(fig_score, use_container_width=True)

# 2. SUBJECT COMPARISONS
with tab_subj:
    st.subheader("Examination Subject-Wise Performance Breakdown")
    subject_cols = [c for c in ["math_score", "science_score", "english_score", "composite_score"] if c in filtered_s.columns]

    if subject_cols:
        col_s1, col_s2 = st.columns([2, 1])
        with col_s1:
            fig_boxes = plot_subject_boxplots(filtered_s, subject_cols, group_col="gender" if "gender" in filtered_s.columns else None)
            st.plotly_chart(fig_boxes, use_container_width=True)
        with col_s2:
            st.markdown("#### Mean Scores by Subject")
            subj_means = filtered_s[subject_cols].agg(['mean', 'median', 'std']).round(2).T
            subj_means.columns = ["Mean", "Median", "Std Dev"]
            st.dataframe(subj_means, use_container_width=True)

            st.write("""
            **Interpretation:** 
            Comparing median lines and IQR spans across subjects reveals whether performance differs by academic domain. 
            Balanced distributions suggest uniform exam difficulty across Math, Science, and English cohorts.
            """)

# 3. ATTENDANCE VS SCORE CORRELATIONS
with tab_corr:
    st.subheader("Attendance vs. Examination Marks: Paired Correlation")

    score_choice = st.selectbox(
        "Select Examination Variable to Correlate with Attendance:",
        [c for c in ["composite_score", "math_score", "science_score", "english_score"] if c in filtered_s.columns]
    )

    if "attendance_percent" in filtered_s.columns and score_choice:
        corr_res = calculate_attendance_performance_correlation(filtered_s, "attendance_percent", score_choice)

        col_c1, col_c2 = st.columns([2, 1])
        with col_c1:
            fig_scatter = plot_scatter_with_trendline(
                filtered_s,
                x_col="attendance_percent",
                y_col=score_choice,
                color_col="gender" if "gender" in filtered_s.columns else None,
                title=f"{score_choice.replace('_', ' ').title()} vs Attendance Percentage (OLS Fit)"
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        with col_c2:
            st.markdown("#### Correlation Metrics")
            if "pearson_r" in corr_res:
                st.metric("Pearson r", f"{corr_res['pearson_r']:.3f}", f"p = {corr_res['pearson_p']:.4f}")
                st.metric("Spearman ρ", f"{corr_res['spearman_rho']:.3f}", f"p = {corr_res['spearman_p']:.4f}")
                st.write(f"**Interpretation:** {corr_res['interpretation']}")
                st.info("⚠️ **Correlation vs. Causation:** "
                        "A statistically weak or near-zero correlation in benchmark data indicates that attendance percentage "
                        "alone does not deterministically dictate exam marks in this cohort without accounting for pedagogical factors.")

        st.markdown("---")
        st.subheader("Pairwise Numerical Correlation Heatmap")
        corr_matrix = calculate_correlations(filtered_s, method="pearson", cols=subject_cols + ["attendance_percent"])
        fig_heat = plot_correlation_heatmap(corr_matrix, title="Inter-Variable Correlation Heatmap (Pearson)")
        st.plotly_chart(fig_heat, use_container_width=True)

# 4. SUBGROUP DISPARITY ANALYSIS
with tab_groups:
    st.subheader("Subgroup Comparisons & Inferential Hypothesis Testing")

    tab_g1, tab_g2, tab_g3 = st.tabs(["👫 Gender Comparison", "🏫 Grade Level Comparison", "🎨 Extracurricular Impact"])

    with tab_g1:
        if "gender" in filtered_s.columns and "composite_score" in filtered_s.columns:
            st.markdown("#### Gender Performance Comparison (Composite Score)")
            g_test = calculate_group_comparisons(filtered_s, group_col="gender", value_col="composite_score")
            st.dataframe(g_test["summary_df"], use_container_width=True)
            st.write(f"**Hypothesis Test Results:** {g_test['interpretation']}")
            fig_g = plot_group_breakdown_bars(filtered_s, "gender", "composite_score", agg="mean")
            st.plotly_chart(fig_g, use_container_width=True)

    with tab_g2:
        if "grade_level" in filtered_s.columns and "attendance_percent" in filtered_s.columns:
            st.markdown("#### Grade Level Attendance Comparison")
            grade_test = calculate_group_comparisons(filtered_s, group_col="grade_level", value_col="attendance_percent")
            st.dataframe(grade_test["summary_df"], use_container_width=True)
            st.write(f"**Hypothesis Test Results:** {grade_test['interpretation']}")
            fig_grade = plot_group_breakdown_bars(filtered_s, "grade_level", "attendance_percent", agg="mean")
            st.plotly_chart(fig_grade, use_container_width=True)

    with tab_g3:
        if "extra_curricular" in filtered_s.columns and "composite_score" in filtered_s.columns:
            st.markdown("#### Extracurricular Involvement vs Composite Score")
            extra_test = calculate_group_comparisons(filtered_s, group_col="extra_curricular", value_col="composite_score")
            st.dataframe(extra_test["summary_df"], use_container_width=True)
            st.write(f"**Hypothesis Test Results:** {extra_test['interpretation']}")
            fig_extra = plot_group_breakdown_bars(filtered_s, "extra_curricular", "composite_score", agg="mean")
            st.plotly_chart(fig_extra, use_container_width=True)
