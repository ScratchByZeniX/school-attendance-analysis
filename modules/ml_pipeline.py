"""
Machine Learning Pipeline Module
Implements leakage-free Scikit-learn pipelines with ColumnTransformer,
cross-validation, regression, classification, residual diagnostics,
and comprehensive model evaluation reporting.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any, List, Tuple, Optional

from sklearn.model_selection import train_test_split, cross_val_score, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def get_eligible_ml_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Identifies candidate target and feature columns,
    strictly omitting identifiers (IDs, names, timestamps).
    """
    if df is None or df.empty:
        return [], []

    forbidden_terms = ["id", "name", "timestamp", "feedback", "suggestion"]
    eligible_cols = []
    for c in df.columns:
        c_l = str(c).lower()
        if any(term in c_l for term in forbidden_terms):
            continue
        eligible_cols.append(c)

    numeric_targets = [c for c in eligible_cols if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 5]
    categorical_targets = [c for c in eligible_cols if 2 <= df[c].nunique() <= 10]

    return eligible_cols, numeric_targets


def validate_data_for_ml(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str]
) -> Tuple[bool, str]:
    """
    Validates dataset adequacy, sample size, target variance, and feature hygiene.
    """
    if df is None or df.empty:
        return False, "Dataset is empty."

    if target_col not in df.columns:
        return False, f"Target variable '{target_col}' not found."

    if not feature_cols:
        return False, "Please select at least one feature."

    if target_col in feature_cols:
        return False, "Target variable cannot also be included as a feature (target leakage)."

    sub_df = df[[target_col] + feature_cols].dropna(subset=[target_col])
    n = len(sub_df)

    if n < 20:
        return False, (
            f"Sample size (n={n}) is insufficient for statistical machine learning. "
            "A minimum of 20 complete cases is required, though n ≥ 100 is recommended for generalizability."
        )

    if sub_df[target_col].nunique() <= 1:
        return False, "Target variable has zero variance (constant values)."

    return True, "Dataset validated successfully."


def run_regression_pipeline(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    model_name: str = "Linear Regression",
    test_size: float = 0.2,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Executes a leakage-free Scikit-learn regression pipeline.
    Applies StandardScaler to numerics and OneHotEncoder to categoricals.
    """
    clean_df = df[[target_col] + feature_cols].dropna(subset=[target_col]).copy()
    X = clean_df[feature_cols]
    y = clean_df[target_col].astype(float)

    # Separate numeric and categorical features
    num_features = [c for c in feature_cols if pd.api.types.is_numeric_dtype(X[c])]
    cat_features = [c for c in feature_cols if c not in num_features]

    # Preprocessors
    transformers = []
    if num_features:
        num_transformer = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(("num", num_transformer, num_features))

    if cat_features:
        cat_transformer = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ])
        transformers.append(("cat", cat_transformer, cat_features))

    preprocessor = ColumnTransformer(transformers=transformers)

    # Select model
    if model_name == "Linear Regression":
        estimator = LinearRegression()
    elif model_name == "Ridge Regression":
        estimator = Ridge(alpha=1.0)
    elif model_name == "Random Forest Regressor":
        estimator = RandomForestRegressor(n_estimators=100, random_state=random_state)
    else:
        estimator = LinearRegression()

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", estimator)
    ])

    # Train / Test split BEFORE any transformation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Fit pipeline
    pipeline.fit(X_train, y_train)

    # Predict
    y_pred_train = pipeline.predict(X_train)
    y_pred_test = pipeline.predict(X_test)

    # Metrics
    mae = mean_absolute_error(y_test, y_pred_test)
    mse = mean_squared_error(y_test, y_pred_test)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred_test)

    # 5-fold cross-validation on full dataset
    cv_folds = min(5, max(2, len(X) // 10))
    cv_scores = cross_val_score(pipeline, X, y, cv=cv_folds, scoring="r2")
    cv_mean = float(cv_scores.mean())
    cv_std = float(cv_scores.std())

    # Residuals
    residuals = y_test - y_pred_test

    # Extract Feature Names and Coefficients if linear
    feature_importance_df = pd.DataFrame()
    try:
        encoded_cat_names = []
        if cat_features:
            cat_encoder = pipeline.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"]
            encoded_cat_names = list(cat_encoder.get_feature_names_out(cat_features))
        all_feature_names = num_features + encoded_cat_names

        if hasattr(estimator, "coef_"):
            coefs = estimator.coef_
            feature_importance_df = pd.DataFrame({
                "Feature": all_feature_names,
                "Coefficient": coefs
            }).sort_values(by="Coefficient", key=abs, ascending=False)
        elif hasattr(estimator, "feature_importances_"):
            importances = estimator.feature_importances_
            feature_importance_df = pd.DataFrame({
                "Feature": all_feature_names,
                "Importance": importances
            }).sort_values(by="Importance", ascending=False)
    except Exception:
        pass

    # Visualizations
    pred_df = pd.DataFrame({"Actual": y_test, "Predicted": y_pred_test})
    scatter_fig = px.scatter(
        pred_df,
        x="Actual",
        y="Predicted",
        title=f"Actual vs Predicted {target_col} (Test Set)",
        template="plotly_white",
        opacity=0.85
    )
    # Perfect 45-degree reference line
    min_val = min(y_test.min(), y_pred_test.min())
    max_val = max(y_test.max(), y_pred_test.max())
    scatter_fig.add_trace(go.Scatter(
        x=[min_val, max_val],
        y=[min_val, max_val],
        mode="lines",
        name="Perfect 1:1 Fit",
        line=dict(color="red", dash="dash")
    ))

    # Residual histogram
    resid_df = pd.DataFrame({"Residuals": residuals})
    resid_fig = px.histogram(
        resid_df,
        x="Residuals",
        nbins=15,
        title="Residual Error Distribution (y_true - y_pred)",
        template="plotly_white",
        color_discrete_sequence=["#6366F1"]
    )
    resid_fig.add_vline(x=0, line_dash="dash", line_color="red")

    # Plain-English Interpretation
    interp = (
        f"The {model_name} model achieved a test R² of {r2:.3f}, meaning it explains approximately "
        f"{max(0, round(r2 * 100, 1))}% of variance in {target_col} on unseen data. "
        f"Mean Absolute Error (MAE) is {mae:.2f} score points, and Root Mean Squared Error (RMSE) is {rmse:.2f}. "
        f"Across {cv_folds}-fold cross validation, the mean R² is {cv_mean:.3f} (±{cv_std:.3f})."
    )

    return {
        "model_name": model_name,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "r2": round(r2, 3),
        "cv_mean": round(cv_mean, 3),
        "cv_std": round(cv_std, 3),
        "interpretation": interp,
        "scatter_fig": scatter_fig,
        "resid_fig": resid_fig,
        "feature_importance_df": feature_importance_df,
        "pipeline": pipeline,
        "feature_cols": feature_cols
    }


def run_classification_pipeline(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    model_name: str = "Logistic Regression",
    test_size: float = 0.2,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Executes a leakage-free Scikit-learn classification pipeline.
    """
    clean_df = df[[target_col] + feature_cols].dropna(subset=[target_col]).copy()
    X = clean_df[feature_cols]
    y = clean_df[target_col].astype(str)

    # Class balance check
    class_counts = y.value_counts()
    if (class_counts < 2).any():
        return {"error": "Some target classes contain fewer than 2 instances. Cannot perform stratified evaluation."}

    num_features = [c for c in feature_cols if pd.api.types.is_numeric_dtype(X[c])]
    cat_features = [c for c in feature_cols if c not in num_features]

    transformers = []
    if num_features:
        num_transformer = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(("num", num_transformer, num_features))

    if cat_features:
        cat_transformer = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ])
        transformers.append(("cat", cat_transformer, cat_features))

    preprocessor = ColumnTransformer(transformers=transformers)

    if model_name == "Logistic Regression":
        estimator = LogisticRegression(max_iter=1000, random_state=random_state)
    elif model_name == "Random Forest Classifier":
        estimator = RandomForestClassifier(n_estimators=100, random_state=random_state)
    else:
        estimator = LogisticRegression(max_iter=1000, random_state=random_state)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", estimator)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    # Confusion matrix
    labels = sorted(list(y.unique()))
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    cm_fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        labels=dict(x="Predicted Class", y="Actual Class"),
        title="Confusion Matrix (Test Set)",
        color_continuous_scale="Blues"
    )
    cm_fig.update_layout(template="plotly_white")

    report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report_dict).transpose().round(3)

    interp = (
        f"The {model_name} classifier achieved an overall test accuracy of {round(acc*100, 1)}%. "
        f"Weighted Precision is {prec:.3f}, Weighted Recall is {rec:.3f}, and Weighted F1-Score is {f1:.3f}."
    )

    return {
        "model_name": model_name,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "accuracy": round(acc, 3),
        "precision": round(prec, 3),
        "recall": round(rec, 3),
        "f1_score": round(f1, 3),
        "cm_fig": cm_fig,
        "report_df": report_df,
        "interpretation": interp,
        "pipeline": pipeline,
        "feature_cols": feature_cols
    }
