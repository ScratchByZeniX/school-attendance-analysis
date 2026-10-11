"""
Page 4: Primary Dataset Analysis
In-depth statistical exploration, frequency distributions, cross-tabulations,
and qualitative thematic analysis for the Primary Student Survey (n=28).
"""

import streamlit as st
import pandas as pd
import numpy as np

from modules.statistics_engine import (
    calculate_numerical_summary,
    calculate_categorical_summary,
    calculate_crosstab_analysis
)
from modules.visualization import (
    plot_distribution,
    plot_correlation_heatmap
)

st.set_page_config(page_title="Primary Survey Analysis", page_icon="📝", layout="wide")

st.title("📝 Primary Student Survey Analysis")
st.markdown("Detailed empirical evaluation of student perceptions, attendance habits, academic brackets, and domestic study factors.")
st.markdown("---")

df_p = st.session_state.get("cleaned_primary_df", None)

if df_p is None:
    st.warning("Please upload or load the Primary Dataset in the Upload page.")
    st.stop()

# Helper to identify question columns robustly
def find_col(keyword_or_num):
    for c in df_p.columns:
        if keyword_or_num in c:
            return c
    return None

col_grade = find_col("1. What is your current class") or find_col("class") or find_col("grade")
col_age = find_col("2. What is your age") or find_col("age")
col_trans = find_col("3. What is your mode") or find_col("transport")
col_days = find_col("4. How many days") or find_col("days")
col_att_band = find_col("5. What is your approximate attendance") or find_col("attendance")
col_abs_freq = find_col("6. How often are you absent")
col_abs_reason = find_col("7. What is the main reason")
col_on_time = find_col("8. Do you arrive at school on time")
col_exam_band = find_col("9. What was your percentage in the last")
col_acad_rate = find_col("10. How would you rate your overall")
col_study_hrs = find_col("11. How many hours do you study")
col_hw = find_col("12. How often do you complete your homework")
col_part = find_col("13. How often do you participate")
col_diff = find_col("14. Do you find it difficult to understand")
col_reg_imp = find_col("15. Do you think regular school attendance")
col_lower_mk = find_col("16. Have you ever received lower marks")
col_better = find_col("17. Do you perform better in subjects")
col_prep = find_col("18. Does missing school affect")
col_motiv = find_col("19. What motivates you")
col_feed = find_col("20. What changes would help you")

# Sidebar interactive filter
with st.sidebar:
    st.header("🔍 Primary Survey Filters")
    filter_grade = "All"
    if col_grade:
        grade_options = ["All"] + sorted(df_p[col_grade].dropna().unique().tolist())
        filter_grade = st.selectbox("Filter by Grade/Class", grade_options)

filtered_df = df_p.copy()
if filter_grade != "All" and col_grade:
    filtered_df = filtered_df[filtered_df[col_grade] == filter_grade]

# Overview metrics
k1, k2, k3, k4 = st.columns(4)
k1.metric("Selected Students", len(filtered_df), f"of {len(df_p)} total")
if col_age and pd.api.types.is_numeric_dtype(filtered_df[col_age]):
    k2.metric("Mean Age", f"{filtered_df[col_age].mean():.1f} yrs")
    k3.metric("Median Age", f"{filtered_df[col_age].median():.0f} yrs")
if col_att_band:
    top_band = filtered_df[col_att_band].mode().iloc[0] if not filtered_df[col_att_band].empty else "N/A"
    k4.metric("Modal Attendance Band", top_band)

st.markdown("<br>", unsafe_allow_html=True)

# Tabs for structured analysis
tab_num, tab_dist, tab_cross, tab_qual = st.tabs([
    "📊 Numerical Summary",
    "📈 Variable Distributions",
    "🔗 Cross-Tabulations & Associations",
    "💬 Student Voice & Qualitative Feedback"
])

# 1. NUMERICAL SUMMARY
with tab_num:
    st.subheader("Descriptive Statistics for Numerical Survey Variables")
    st.caption("Calculates mean, median, mode, min, max, range, variance, std dev, and IQR.")
    num_sum = calculate_numerical_summary(filtered_df)
    if not num_sum.empty:
        st.dataframe(num_sum, use_container_width=True)
        st.info("💡 **Methodological Note:** Survey responses in the primary dataset predominantly represent ordinal rating scales and ranges. "
                "Only genuine interval/ratio variables (such as student age) are treated with continuous parametric metrics to avoid invalid mathematical distortion.")
    else:
        st.info("No purely continuous numerical variables found in current subset.")

# 2. VARIABLE DISTRIBUTIONS
with tab_dist:
    st.subheader("Frequency Distributions of Key Educational Dimensions")

    c1, c2 = st.columns(2)
    with c1:
        if col_att_band:
            fig_att = plot_distribution(filtered_df, col_att_band, title="Self-Reported Attendance Percentage Bands")
            st.plotly_chart(fig_att, use_container_width=True)
            with st.expander("View Attendance Frequency Table"):
                st.dataframe(calculate_categorical_summary(filtered_df, col_att_band), use_container_width=True)

    with c2:
        if col_exam_band:
            fig_exam = plot_distribution(filtered_df, col_exam_band, title="Examination Score Percentage Bands")
            st.plotly_chart(fig_exam, use_container_width=True)
            with st.expander("View Exam Performance Frequency Table"):
                st.dataframe(calculate_categorical_summary(filtered_df, col_exam_band), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        if col_abs_reason:
            fig_abs = plot_distribution(filtered_df, col_abs_reason, title="Primary Reasons for Student Absence")
            st.plotly_chart(fig_abs, use_container_width=True)
            with st.expander("View Absence Reasons Table"):
                st.dataframe(calculate_categorical_summary(filtered_df, col_abs_reason), use_container_width=True)

    with c4:
        if col_study_hrs:
            fig_study = plot_distribution(filtered_df, col_study_hrs, title="Daily Home Study Hours")
            st.plotly_chart(fig_study, use_container_width=True)
            with st.expander("View Study Hours Table"):
                st.dataframe(calculate_categorical_summary(filtered_df, col_study_hrs), use_container_width=True)

    c5, c6 = st.columns(2)
    with c5:
        if col_motiv:
            fig_mot = plot_distribution(filtered_df, col_motiv, title="Attendance Motivators")
            st.plotly_chart(fig_mot, use_container_width=True)

    with c6:
        if col_on_time:
            fig_ontime = plot_distribution(filtered_df, col_on_time, title="Punctuality / Arrives on Time")
            st.plotly_chart(fig_ontime, use_container_width=True)

# 3. CROSS-TABULATIONS & ASSOCIATIONS
with tab_cross:
    st.subheader("Bivariate Cross-Tabulation & Independence Testing")
    st.caption("Investigate relationships between attendance brackets and academic outcomes.")

    if col_att_band and col_exam_band:
        crosstab_res = calculate_crosstab_analysis(filtered_df, col_att_band, col_exam_band)
        if "crosstab_counts" in crosstab_res:
            st.markdown("#### Contingency Table: Attendance Band vs. Examination Band (Counts)")
            st.dataframe(crosstab_res["crosstab_counts"], use_container_width=True)

            st.markdown("#### Row-wise Percentages (%)")
            st.dataframe(crosstab_res["crosstab_percentages"], use_container_width=True)

            st.write(f"**Statistical Test:** {crosstab_res['interpretation']}")
            if crosstab_res["warning"]:
                st.warning(crosstab_res["warning"])

    st.markdown("---")
    st.subheader("Custom Cross-Tabulation Selector")
    cat_cols = [c for c in filtered_df.columns if filtered_df[c].nunique() < 10 and "name" not in c.lower()]
    if len(cat_cols) >= 2:
        col_sel1, col_sel2 = st.columns(2)
        with col_sel1:
            var_x = st.selectbox("Select Independent Variable (Row)", cat_cols, index=0)
        with col_sel2:
            var_y = st.selectbox("Select Dependent Variable (Column)", cat_cols, index=min(1, len(cat_cols)-1))

        if var_x != var_y:
            custom_ct = calculate_crosstab_analysis(filtered_df, var_x, var_y)
            if "crosstab_counts" in custom_ct:
                st.dataframe(custom_ct["crosstab_counts"], use_container_width=True)
                st.write(custom_ct["interpretation"])

# 4. QUALITATIVE STUDENT VOICE
with tab_qual:
    st.subheader("💬 Student Voice & Open-Ended Suggestions")
    st.caption("Responses to: 'What changes would help you improve your attendance and academic performance?'")

    if col_feed:
        feedbacks = filtered_df[[col_feed]].dropna()
        # Filter out NA / na
        meaningful = feedbacks[~feedbacks[col_feed].astype(str).str.lower().isin(["na", "good", "none", "learning"])]

        st.markdown(f"**Found {len(meaningful)} detailed student suggestions:**")
        for i, row in enumerate(meaningful[col_feed].tolist(), 1):
            st.markdown(f"> **Student {i}:** *\"{row.strip()}\"*")

        st.markdown("---")
        st.subheader("Common Thematic Pillars Identified in Student Feedback")
        col_t1, col_t2, col_t3 = st.columns(3)
        with col_t1:
            st.info("🏫 **Pedagogy & Classroom Atmosphere**\n"
                    "- Interactive lectures over rote delivery\n"
                    "- Teacher patience, understanding, and empathy\n"
                    "- Creative, engaging lesson demonstrations")
        with col_t2:
            st.success("🕒 **Scheduling & Flexibility**\n"
                       "- Breaks between demanding lecture blocks\n"
                       "- Hybrid/online lecture recordings for genuine illness\n"
                       "- Well-balanced physical education & study hours")
        with col_t3:
            st.warning("📚 **Academic Support & Mentorship**\n"
                       "- Guidance on self-study and revision habits\n"
                       "- Regular low-stakes test practice\n"
                       "- Clear feedback rather than punitive measures")
    else:
        st.info("No open feedback column identified.")
