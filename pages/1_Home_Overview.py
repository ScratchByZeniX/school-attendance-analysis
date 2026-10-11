"""
Page 1: Home & Project Overview
Detailed methodology, problem framing, population vs sample definitions, and ethical standards.
"""

import streamlit as st
import pandas as pd

st.set_page_config(page_title="Project Overview - Attendance & Performance", page_icon="📖", layout="wide")

st.title("📖 Project Overview & Research Methodology")
st.markdown("### Attendance & Performance Pattern Analysis in Schools")
st.markdown("---")

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("1. Problem Statement")
    st.write("""
    Regular school attendance has long been heralded by educators and policymakers as a cornerstone of academic success. 
    However, conventional assumptions often oversimplify the attendance-performance relationship. Does attending 95% of classes 
    automatically guarantee high marks, or are intrinsic study habits, homework diligence, and classroom quality the true differentiators? 
    Furthermore, what factors actually drive absenteeism—are students falling ill, managing family duties, disengaging from repetitive instruction, 
    or facing commuting barriers?
    
    This project empirically analyzes real student perspectives collected through primary surveying alongside a larger standardized 
    student performance dataset to uncover nuanced, actionable patterns.
    """)

    st.subheader("2. Statistical Methodology Framework")
    st.markdown("""
    To maintain the highest data science rigor, we establish explicit methodological boundaries:
    
    - **Target Population:** Secondary school students in grades 8 through 12.
    - **Primary Sample ($n = 28$):** Non-probability convenience sample collected via Google Forms. 
      Provides rich qualitative context, self-reported ranges, and student perspectives, but must **not** be treated as a definitive representation of the entire population.
    - **Secondary Benchmark ($n = 250$):** Standardized educational dataset with exact continuous measurements (attendance percentages, subject-specific exam scores).
    - **Descriptive vs. Inferential Statistics:** Descriptive summaries characterize the observed samples. Inferential hypothesis tests (such as Welch's t-test, ANOVA, or Chi-Square) are applied only when statistical assumptions (normality, expected cell counts) are satisfied or explicitly caveated.
    """)

with col2:
    st.info("### 🎯 Core Objectives\n"
            "1. **Audit Data Quality:** Detect anomalies, duplicate vectors, and handle anonymous surveys ethically.\n"
            "2. **Evaluate Correlations:** Quantify paired attendance vs marks relationships.\n"
            "3. **Analyze Disparities:** Compare performance across grades, gender, and study groups.\n"
            "4. **Cross-Dataset Mapping:** Align categorical bands with continuous benchmarks.\n"
            "5. **Predictive Modeling:** Train Scikit-learn regression/classification pipelines without data leakage.")

    st.success("### 🛡️ Ethical & Privacy Guarantees\n"
               "- **Zero Silent Alteration:** Original records are immutable unless explicit cleaning rules are activated.\n"
               "- **Anonymous Students:** Blank names are preserved and never falsely flagged as duplicate students.\n"
               "- **Local Execution:** No student data is transmitted to third-party APIs or external services.")

st.markdown("---")
st.subheader("3. Data Architecture Summary")

c1, c2 = st.columns(2)
with c1:
    st.markdown("#### Primary Survey Dataset (Google Form / Excel)")
    if "cleaned_primary_df" in st.session_state and st.session_state.cleaned_primary_df is not None:
        p_df = st.session_state.cleaned_primary_df
        st.write(f"- **Records:** `{len(p_df)}` rows")
        st.write(f"- **Variables:** `{len(p_df.columns)}` questions / fields")
        st.write(f"- **Data Types:** Categorical bands, Likert scales, open-ended feedback")
        with st.expander("Preview Primary Variables"):
            st.dataframe(pd.DataFrame({"Column Name": p_df.columns}), use_container_width=True)
    else:
        st.warning("Primary dataset not loaded yet.")

with c2:
    st.markdown("#### Secondary Educational Benchmark Dataset")
    if "cleaned_secondary_df" in st.session_state and st.session_state.cleaned_secondary_df is not None:
        s_df = st.session_state.cleaned_secondary_df
        st.write(f"- **Records:** `{len(s_df)}` rows")
        st.write(f"- **Variables:** `{len(s_df.columns)}` features")
        st.write(f"- **Data Types:** Continuous scores (0–100), float attendance, demographic factors")
        with st.expander("Preview Secondary Variables"):
            st.dataframe(pd.DataFrame({"Column Name": s_df.columns}), use_container_width=True)
    else:
        st.warning("Secondary dataset not loaded yet.")
