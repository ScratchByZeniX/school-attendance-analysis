"""
Page 7: Machine Learning Modeling & Diagnostics
Leakage-free Scikit-learn regression and classification pipelines,
cross-validation, residual analysis, feature importances, and model limitations.
"""

import streamlit as st
import pandas as pd
import numpy as np

from modules.ml_pipeline import (
    get_eligible_ml_columns,
    validate_data_for_ml,
    run_regression_pipeline,
    run_classification_pipeline
)

st.set_page_config(page_title="Machine Learning - Attendance & Performance", page_icon="🤖", layout="wide")

st.title("🤖 Machine Learning Modeling & Predictive Diagnostics")
st.markdown("Train and evaluate Scikit-learn regression and classification pipelines with strict leakage prevention and cross-validation.")
st.markdown("---")

# Model Type Selector
ml_mode = st.radio(
    "Choose Modeling Task:",
    ["📈 Continuous Exam Score Prediction (Regression)", "🏷️ Academic Performance Tier Prediction (Classification)"],
    horizontal=True
)

st.markdown("<br>", unsafe_allow_html=True)

# Dataset choice
ds_choice = st.selectbox(
    "Select Dataset for Modeling:",
    ["Secondary Benchmark Dataset (n=250, Recommended)", "Primary Survey Dataset (n=28, Tiny Sample Warning)"]
)

if "Secondary" in ds_choice:
    model_df = st.session_state.get("cleaned_secondary_df", None)
    is_primary = False
else:
    model_df = st.session_state.get("cleaned_primary_df", None)
    is_primary = True

if model_df is None:
    st.warning("Selected dataset is not loaded. Please visit the Upload page.")
    st.stop()

if is_primary:
    st.error(
        "⚠️ **High Overfitting Risk (n = 28):** "
        "The primary survey sample contains only 28 observations. Training machine learning models on samples smaller "
        "than n = 30 violates standard statistical power criteria and leads to severe sampling variance. "
        "We strongly recommend using the Secondary Benchmark dataset for machine learning."
    )

# Get eligible columns
eligible_cols, num_targets = get_eligible_ml_columns(model_df)

if not eligible_cols:
    st.warning("No eligible feature columns available for modeling.")
    st.stop()

# ----------------- REGRESSION TASK -----------------
if "Regression" in ml_mode:
    st.subheader("Continuous Academic Score Prediction (Regression)")
    st.caption("Predict continuous marks (0–100) using student attendance, grade level, and demographic factors.")

    c1, c2 = st.columns([1, 1])

    with c1:
        default_target_idx = 0
        if "composite_score" in num_targets:
            default_target_idx = num_targets.index("composite_score")
        elif "math_score" in num_targets:
            default_target_idx = num_targets.index("math_score")

        target_col = st.selectbox("Target Variable (Continuous Y):", num_targets, index=default_target_idx)

        avail_features = [c for c in eligible_cols if c != target_col]
        selected_features = st.multiselect(
            "Predictor Features (X):",
            avail_features,
            default=[c for c in avail_features if c in ["attendance_percent", "gender", "grade_level", "study_group", "extra_curricular"]] or avail_features[:4]
        )

    with c2:
        model_type = st.selectbox(
            "Select Regression Algorithm:",
            ["Linear Regression", "Ridge Regression", "Random Forest Regressor"]
        )
        test_size = st.slider("Test Set Split Ratio:", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
        seed = st.number_input("Random Seed (Reproducibility):", value=42, step=1)

    train_btn = st.button("🚀 Train & Evaluate Regression Pipeline")

    if train_btn:
        is_valid, msg = validate_data_for_ml(model_df, target_col, selected_features)
        if not is_valid:
            st.error(msg)
        else:
            with st.spinner("Training Scikit-learn Pipeline with ColumnTransformer..."):
                results = run_regression_pipeline(
                    df=model_df,
                    target_col=target_col,
                    feature_cols=selected_features,
                    model_name=model_type,
                    test_size=test_size,
                    random_state=int(seed)
                )
                st.session_state.last_ml_results = results

    if st.session_state.last_ml_results and "r2" in st.session_state.last_ml_results:
        res = st.session_state.last_ml_results
        st.success("Pipeline executed successfully without data leakage!")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test R² Score", f"{res['r2']:.3f}", help="Proportion of variance explained on unseen test set")
        m2.metric("Mean Absolute Error (MAE)", f"{res['mae']:.2f} pts")
        m3.metric("Root Mean Squared Error (RMSE)", f"{res['rmse']:.2f} pts")
        m4.metric("5-Fold CV Mean R²", f"{res['cv_mean']:.3f} (±{res['cv_std']:.2f})")

        st.markdown(f"**Diagnostic Narrative:** {res['interpretation']}")

        col_g1, col_g2 = st.columns(2)
        with col_g1:
            st.plotly_chart(res["scatter_fig"], use_container_width=True)
        with col_g2:
            st.plotly_chart(res["resid_fig"], use_container_width=True)

        if not res["feature_importance_df"].empty:
            st.markdown("#### Feature Coefficients / Relative Importance")
            st.dataframe(res["feature_importance_df"], use_container_width=True)

        if "pipeline" in res:
            st.markdown("---")
            st.subheader("🔮 Test Model on New Student Inputs")
            st.caption("Input custom student attributes below to test the trained model on new observations in real time.")
            with st.form("new_student_pred_form"):
                input_data = {}
                cols_form = st.columns(min(len(res["feature_cols"]), 4))
                for idx, feat in enumerate(res["feature_cols"]):
                    with cols_form[idx % len(cols_form)]:
                        if pd.api.types.is_numeric_dtype(model_df[feat]):
                            min_f = float(model_df[feat].min())
                            max_f = float(model_df[feat].max())
                            mean_f = float(model_df[feat].mean())
                            input_data[feat] = st.slider(f"{feat}:", min_value=round(min_f, 1), max_value=round(max_f, 1), value=round(mean_f, 1))
                        else:
                            unique_vals = sorted(model_df[feat].dropna().unique().tolist())
                            input_data[feat] = st.selectbox(f"{feat}:", unique_vals)
                submit_pred = st.form_submit_button("🎯 Predict Student Score")
                if submit_pred:
                    new_df = pd.DataFrame([input_data])
                    pred_val = float(res["pipeline"].predict(new_df)[0])
                    st.metric(label=f"Predicted {target_col}", value=f"{pred_val:.1f} / 100")

# ----------------- CLASSIFICATION TASK -----------------
else:
    st.subheader("Categorical Performance Tier Prediction (Classification)")
    st.caption("Classify students into academic performance tiers.")

    # Create synthetic performance tier if not present in secondary
    if "Secondary" in ds_choice and "composite_score" in model_df.columns:
        if "performance_tier" not in model_df.columns:
            model_df["performance_tier"] = pd.cut(
                model_df["composite_score"],
                bins=[0, 60, 75, 100],
                labels=["Needs Support (<60%)", "Competent (60-75%)", "High Achiever (>75%)"]
            ).astype(str)

    eligible_cat_targets = [c for c in model_df.columns if 2 <= model_df[c].nunique() <= 6 and "id" not in c.lower() and "name" not in c.lower()]

    c1, c2 = st.columns(2)
    with c1:
        target_cat = st.selectbox("Target Classification Variable (Y):", eligible_cat_targets, index=0)
        avail_clf_feats = [c for c in eligible_cols if c != target_cat and c != "composite_score"]
        selected_clf_feats = st.multiselect(
            "Predictor Features (X):",
            avail_clf_feats,
            default=[c for c in avail_clf_feats if c in ["attendance_percent", "grade_level", "study_group", "extra_curricular"]] or avail_clf_feats[:3]
        )

    with c2:
        clf_model_type = st.selectbox("Select Classification Algorithm:", ["Logistic Regression", "Random Forest Classifier"])
        test_size_clf = st.slider("Test Set Split Ratio:", min_value=0.1, max_value=0.4, value=0.2, step=0.05, key="clf_split")
        seed_clf = st.number_input("Random Seed:", value=42, step=1, key="clf_seed")

    train_clf_btn = st.button("🚀 Train & Evaluate Classification Pipeline")

    if train_clf_btn:
        is_valid, msg = validate_data_for_ml(model_df, target_cat, selected_clf_feats)
        if not is_valid:
            st.error(msg)
        else:
            with st.spinner("Training Classification Pipeline..."):
                clf_results = run_classification_pipeline(
                    df=model_df,
                    target_col=target_cat,
                    feature_cols=selected_clf_feats,
                    model_name=clf_model_type,
                    test_size=test_size_clf,
                    random_state=int(seed_clf)
                )
                if "error" in clf_results:
                    st.error(clf_results["error"])
                else:
                    st.session_state.last_ml_results = clf_results

    if st.session_state.last_ml_results and "accuracy" in st.session_state.last_ml_results:
        res = st.session_state.last_ml_results
        st.success("Classification pipeline executed successfully!")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test Accuracy", f"{res['accuracy']*100:.1f}%")
        m2.metric("Weighted Precision", f"{res['precision']:.3f}")
        m3.metric("Weighted Recall", f"{res['recall']:.3f}")
        m4.metric("Weighted F1-Score", f"{res['f1_score']:.3f}")

        col_cm1, col_cm2 = st.columns([1, 1])
        with col_cm1:
            st.plotly_chart(res["cm_fig"], use_container_width=True)
        with col_cm2:
            st.markdown("#### Detailed Classification Report")
            st.dataframe(res["report_df"], use_container_width=True)

        if "pipeline" in res:
            st.markdown("---")
            st.subheader("🔮 Test Classifier on New Student Inputs")
            st.caption("Input custom student attributes below to test the trained classifier on new observations in real time.")
            with st.form("new_student_clf_form"):
                input_data = {}
                cols_form = st.columns(min(len(res["feature_cols"]), 4))
                for idx, feat in enumerate(res["feature_cols"]):
                    with cols_form[idx % len(cols_form)]:
                        if pd.api.types.is_numeric_dtype(model_df[feat]):
                            min_f = float(model_df[feat].min())
                            max_f = float(model_df[feat].max())
                            mean_f = float(model_df[feat].mean())
                            input_data[feat] = st.slider(f"{feat}:", min_value=round(min_f, 1), max_value=round(max_f, 1), value=round(mean_f, 1), key=f"clf_in_{feat}")
                        else:
                            unique_vals = sorted(model_df[feat].dropna().unique().tolist())
                            input_data[feat] = st.selectbox(f"{feat}:", unique_vals, key=f"clf_in_{feat}")
                submit_clf = st.form_submit_button("🎯 Predict Performance Tier")
                if submit_clf:
                    new_df = pd.DataFrame([input_data])
                    pred_class = str(res["pipeline"].predict(new_df)[0])
                    st.success(f"Predicted Performance Tier: **{pred_class}**")

st.markdown("---")
st.subheader("🛡️ Model Governance & Real-World Caveats")
st.warning("""
1. **Benchmark / Simulated Nature:** Public educational datasets often simulate student scores with uniform variances. Real-world student trajectories involve unobserved variables (sleep quality, mental health, socio-economic status, pedagogical skill).
2. **Deterministic Fallacy:** Machine learning models should **never** be used for automated punitive tracking or high-stakes admissions decisions.
3. **No Student IDs / PII:** Identification tags (student IDs, names) are strictly excluded from predictive pipelines to prevent identity leakage.
""")
