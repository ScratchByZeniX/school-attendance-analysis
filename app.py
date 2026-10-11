"""
Student Attendance & Performance Pattern Analysis in Schools
Main Streamlit Entrypoint and Navigation Hub.
"""

import streamlit as st
import os
import sys

# Ensure modules directory is importable
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from modules.data_loader import load_default_primary, load_default_secondary
from modules.data_cleaner import clean_dataset

# Page configuration
st.set_page_config(
    page_title="Attendance & Performance Pattern Analysis",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .kpi-card {
        background-color: #F8FAFC;
        border-radius: 10px;
        padding: 18px;
        border-left: 5px solid #2563EB;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .kpi-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #1E293B;
    }
    .kpi-label {
        font-size: 0.9rem;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .stAlert {
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initializes global session state variables and preloads baseline datasets."""
    if "raw_primary_df" not in st.session_state:
        default_p = load_default_primary()
        st.session_state.raw_primary_df = default_p
        if default_p is not None:
            cleaned_p, audit_p = clean_dataset(
                default_p,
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
            st.session_state.cleaned_primary_df = cleaned_p
            st.session_state.primary_audit_df = audit_p
        else:
            st.session_state.cleaned_primary_df = None
            st.session_state.primary_audit_df = None

    if "raw_secondary_df" not in st.session_state:
        default_s = load_default_secondary()
        st.session_state.raw_secondary_df = default_s
        if default_s is not None:
            cleaned_s, audit_s = clean_dataset(
                default_s,
                options={
                    "strip_header_spaces": True,
                    "strip_cell_spaces": True,
                    "calculate_composite_score": True,
                    "drop_exact_duplicates": False
                },
                dataset_type="secondary"
            )
            st.session_state.cleaned_secondary_df = cleaned_s
            st.session_state.secondary_audit_df = audit_s
        else:
            st.session_state.cleaned_secondary_df = None
            st.session_state.secondary_audit_df = None

    if "last_ml_results" not in st.session_state:
        st.session_state.last_ml_results = None


init_session_state()

# Sidebar branding & quick status
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/education.png", width=64)
    st.title("School Attendance & Performance Dashboard")
    st.caption("College Data Science Capstone Project")
    st.markdown("---")

    p_status = "✅ Ready" if st.session_state.cleaned_primary_df is not None else "⚠️ Not Loaded"
    p_len = len(st.session_state.cleaned_primary_df) if st.session_state.cleaned_primary_df is not None else 0
    s_status = "✅ Ready" if st.session_state.cleaned_secondary_df is not None else "⚠️ Not Loaded"
    s_len = len(st.session_state.cleaned_secondary_df) if st.session_state.cleaned_secondary_df is not None else 0

    st.markdown(f"**Primary Survey:** {p_status} (`n={p_len}`)")
    st.markdown(f"**Secondary Benchmark:** {s_status} (`n={s_len}`)")
    st.markdown("---")
    st.info("Use the navigation menu above to explore all 9 project sections.")

# Main page landing view
st.markdown('<div class="main-header">🎓 Attendance & Performance Pattern Analysis in Schools</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">An empirical investigation comparing student survey perceptions with public educational performance benchmarks.</div>', unsafe_allow_html=True)

# Top KPIs
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown("""
    <div class="kpi-card">
        <div class="kpi-label">Primary Sample Size</div>
        <div class="kpi-value">{} students</div>
    </div>
    """.format(len(st.session_state.cleaned_primary_df) if st.session_state.cleaned_primary_df is not None else 0), unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="kpi-card">
        <div class="kpi-label">Secondary Sample Size</div>
        <div class="kpi-value">{} records</div>
    </div>
    """.format(len(st.session_state.cleaned_secondary_df) if st.session_state.cleaned_secondary_df is not None else 0), unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="kpi-card">
        <div class="kpi-label">Primary Variables</div>
        <div class="kpi-value">{} attributes</div>
    </div>
    """.format(len(st.session_state.cleaned_primary_df.columns) if st.session_state.cleaned_primary_df is not None else 0), unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="kpi-card">
        <div class="kpi-label">Methodology Type</div>
        <div class="kpi-value">Dual-Cohort</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Quick Overview & Navigation Tabs
tab1, tab2, tab3 = st.tabs(["📌 Project Overview", "🔬 Core Research Questions", "📖 Page Guide"])

with tab1:
    st.subheader("Project Motivation & Background")
    st.write("""
    School absenteeism is a critical challenge in primary and secondary education. 
    Educational research demonstrates that persistent absenteeism correlates with learning loss, lower graduation rates, 
    and heightened academic anxiety. 

    This application integrates two complementary data streams:
    - **Primary Survey ($n=28$):** Captures individual student perspectives, daily study habits, punctuality, 
      reasons for missing school (e.g., illness, personal responsibilities), motivations, and student feedback.
    - **Secondary Educational Benchmark ($n=250$):** A standardized dataset measuring exact attendance percentages 
      against numerical examination scores across Mathematics, Science, and English, stratified by grade level, gender, study group, and extracurriculars.
    """)

    st.warning("""
    **Methodological Ground Rule:** 
    The primary survey is a small non-probability convenience sample ($n=28$). 
    The secondary dataset is a standardized benchmark ($n=250$). 
    To maintain statistical validity, we never force an artificial record-level merge without user confirmation, 
    and all statistical claims strictly distinguish descriptive observations from inferential generalizations.
    """)

with tab2:
    st.subheader("Core Research Questions Under Investigation")
    st.markdown("""
    1. **Does Attendance Directly Correlate with Exam Marks?**  
       Is the relationship strictly linear, or does attendance serve as a threshold requirement rather than a guarantee of academic excellence?
    2. **What are the Primary Impediments to Regular School Attendance?**  
       Do students miss school due to lack of academic interest, transport challenges, or health and family responsibilities?
    3. **Do Home Study Hours and Homework Habits Moderate the Impact of Absence?**  
       Can disciplined domestic study habits buffer against lost classroom instruction?
    4. **Are Subgroup Disparities Present in Attendance and Performance?**  
       Do attendance and subject mastery vary across gender cohorts or grade levels?
    5. **Is Student-Level Examination Score Predictable using Machine Learning?**  
       Can linear or ensemble models accurately predict student marks without overfitting on limited observations?
    """)

with tab3:
    st.subheader("Dashboard Navigation Guide")
    st.markdown("""
    - **1. Home / Overview:** Project framework, methodology definitions, and research questions.
    - **2. Upload Datasets:** Upload custom CSV/Excel files or reload the baseline datasets.
    - **3. Data Quality & Cleaning:** Audit missingness, invalid entries (e.g., non-numeric age), and configure transparent cleaning rules.
    - **4. Primary Dataset Analysis:** Deep dive into survey questions, cross-tabulations, and qualitative feedback.
    - **5. Public Dataset Analysis:** Statistical exploration of continuous subject marks, attendance distributions, and ANOVA tests.
    - **6. Statistical Comparison:** Map equivalent columns, bin continuous metrics, and compare primary vs secondary cohorts.
    - **7. Machine Learning:** Leakage-free Scikit-learn regression and classification pipelines with residual diagnostics.
    - **8. Findings & Conclusion:** Comprehensive data-driven answers to research hypotheses and administrative recommendations.
    - **9. Download Reports:** Export cleaned CSVs, statistical summary tables, Markdown analysis reports, and complete project ZIP.
    """)
