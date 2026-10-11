# Attendance & Performance Pattern Analysis in Schools

An empirical, interactive data science and statistics dashboard built with **Python, Streamlit, Pandas, NumPy, Matplotlib, Seaborn, Plotly, and Scikit-learn**.

The project investigates whether regular school attendance translates directly into academic achievement, identifies primary drivers of student absenteeism, examines subgroup variations, and evaluates predictive modeling feasibility using a dual-cohort methodology.

---

## 📌 Project Overview & Research Methodology

The application analyzes and compares two distinct datasets:

1. **Primary Dataset (n = 28):** Real student survey data collected via Google Forms / Excel across classes 8 through 12. Captures student perceptions, self-reported attendance brackets, examination score ranges, daily domestic study hours, homework completion, classroom participation, reasons for absence, attendance motivations, and open qualitative feedback.
2. **Secondary Dataset (n = 250):** A standardized educational benchmark dataset featuring exact continuous examination scores (Mathematics, Science, English), continuous attendance percentages, gender, grade level (Grades 9–12), study groups, and extracurricular involvement.

### Key Methodological Safeguards
- **Population vs. Sample Distinction:** The primary survey is a non-probability convenience sample ($n=28$). It is analyzed with descriptive summaries and non-parametric rank tests without asserting unwarranted population-level generalizations.
- **Zero Silent Data Modification:** Every data cleaning action (handling invalid entries like non-numeric age, trimming whitespace, labeling anonymous respondents) is user-controlled and logged in an audit report.
- **Anonymous Respondent Preservation:** Blank student names reflect voluntary survey anonymity and are **never** treated as duplicate students.
- **No Forced Artificial Merging:** The primary and secondary datasets differ in sampling design, granularity, and measurement units. Rather than forcing an invalid row-level join, the application bridges them through dynamic column mapping and survey-aligned categorical binning.
- **Leakage-Free Machine Learning:** All predictive pipelines use Scikit-learn `Pipeline` and `ColumnTransformer` to enforce strict train/test isolation, reproducible seeds, cross-validation, and transparent model limitation reporting.

---

## 🗂️ Project Directory Structure

```
student_attendance_analysis/
├── app.py                              # Main navigation hub and KPI dashboard
├── requirements.txt                    # Project dependencies
├── README.md                           # Documentation and user manual
├── test_suite.py                       # Automated unit and integration test suite
├── data/
│   ├── primary_student_survey.csv      # Primary survey dataset (n=28)
│   └── secondary_student_performance.csv # Secondary benchmark dataset (n=250)
├── modules/
│   ├── __init__.py
│   ├── data_loader.py                  # CSV & Excel readers, schema summaries
│   ├── data_cleaner.py                 # Anomaly detection, quality auditing, audit trails
│   ├── statistics_engine.py            # Descriptive stats, correlations, hypothesis testing
│   ├── visualization.py                # Interactive Plotly and Seaborn chart builders
│   ├── comparative_analysis.py         # Column mapping, category binning, comparison tables
│   ├── ml_pipeline.py                  # Leakage-free regression and classification pipelines
│   └── report_generator.py             # Academic Markdown report generator & ZIP packager
└── pages/
    ├── 1_Home_Overview.py              # Problem framing and methodology definitions
    ├── 2_Upload_Data.py                # File upload interface (CSV/Excel) & inspection
    ├── 3_Data_Quality_Cleaning.py      # Quality diagnostics, anomaly fixes, audit diffs
    ├── 4_Primary_Analysis.py           # Survey distributions, cross-tabs, student voices
    ├── 5_Public_Analysis.py            # Benchmark statistics, subject boxplots, correlations
    ├── 6_Statistical_Comparison.py     # Cross-cohort column mapping and comparisons
    ├── 7_Machine_Learning.py           # Regression, classification, and residual analysis
    ├── 8_Findings_Conclusion.py        # Synthesized findings, hypotheses answers, recommendations
    └── 9_Download_Reports.py           # Export cleaned CSVs, summary tables, report, and ZIP
```

---

## 🚀 Installation & Execution Instructions

### 1. Prerequisites
- Python 3.10+ installed.
- (Recommended) Create an isolated virtual environment:

```bash
# Clone or navigate to the project root directory
cd student_attendance_analysis

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Windows Command Prompt:
.\.venv\Scripts\activate.bat
# Linux / macOS:
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the Streamlit Dashboard
```bash
streamlit run app.py
```
The interactive application will automatically launch in your default web browser at `http://localhost:8501`.

---

## 💻 Dashboard Features & Page Guide

| Page | Feature Description |
| :--- | :--- |
| **1. Home / Overview** | Problem statement, methodology boundaries, sample size indicators, ethical guidelines. |
| **2. Upload Datasets** | Upload custom `.csv`, `.xlsx`, or `.xls` files for primary and secondary data, view row/column counts, missing cell rates, inferred dtypes, and raw previews. |
| **3. Data Quality & Cleaning** | Diagnostic audits for anomalies (e.g. non-numeric string `"Sigma male"` in age), unicode dash normalization (`–` $\rightarrow$ `-`), whitespace trimming, blank name preservation, and before-and-after audit logs. |
| **4. Primary Survey Analysis** | Descriptive metrics, attendance bracket histograms, exam percentage distributions, daily study hours, reasons for absence, Chi-Square cross-tabulations, and qualitative feedback synthesis. |
| **5. Public Benchmark Analysis** | Descriptive statistics (Mean, Median, Std, IQR, Skewness), subject-wise comparisons (Math, Science, English), OLS attendance vs score scatter plots with Pearson & Spearman correlations, and subgroup hypothesis testing (Welch's t-test, ANOVA). |
| **6. Statistical Comparison** | Interactive column mapping UI, aligned categorical binning of continuous secondary metrics into survey brackets, side-by-side frequency tables, and comparative charts. |
| **7. Machine Learning** | Scikit-learn regression (`Linear Regression`, `Ridge`, `Random Forest`) and classification (`Logistic Regression`, `Random Forest`) pipelines, cross-validation, MAE/RMSE/R² metrics, confusion matrices, residual error distributions, and feature importances. |
| **8. Findings & Conclusions** | Empirical answers to core research hypotheses, analysis of home study buffering effects, threats to validity, and actionable recommendations for school leadership. |
| **9. Download Reports** | One-click downloads for cleaned CSV files, statistical summary tables, complete Markdown academic report, and a packaged `.zip` project archive. |

---

## 🧪 Testing the Application

To execute the automated unit and integration test suite:

```bash
python test_suite.py
```

The test suite validates:
- Ingestion of primary and secondary CSV datasets.
- Anomaly detection and user-guided cleaning without data loss.
- Parametric and non-parametric statistical computations.
- Cross-dataset column mapping and ordinal binning.
- Machine learning regression and classification pipeline execution.
- In-memory ZIP packaging and Markdown report compilation.

---

## 📊 Summary of Key Empirical Findings

1. **Attendance as a Prerequisite, Not a Guarantee:** Physical presence in class provides access to instruction, but attendance percentage alone exhibits a weak correlation with examination scores ($|r| < 0.15$). Independent study habits and homework discipline are the primary determinants of academic mastery.
2. **Health and Domestic Hardships Drive Absenteeism:** In the primary survey, illness accounts for the largest proportion of absences (~40%), followed by personal/family commitments (~25%). Blanket punitive attendance mandates unfairly penalize students confronting medical or domestic emergencies.
3. **Home Study Diligence Buffers Lost Classroom Time:** Students engaging in $\ge 2$ hours of daily domestic study maintain above-average examination brackets even when confronting periodic absences.
4. **Student Voice Recommendations:** Qualitative feedback from students strongly calls for interactive teaching methods over monotonous lecture delivery, scheduled rest breaks between intensive classes, and hybrid catch-up materials for legitimate absences.

---

## 🛡️ License & Ethics Notice

This project was developed for academic data science coursework. Uploaded student survey responses are processed entirely in local memory and are never transmitted to external APIs or commercial services.
