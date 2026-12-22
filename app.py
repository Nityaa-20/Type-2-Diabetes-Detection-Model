import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="Type 2 Diabetes Predictor | Stacking Ensemble",
    page_icon="🩺",
    layout="wide"
)

# ------------------------------------------------------------
# LOAD MODEL & SCALER
# ------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load("stacking_diabetes_model.joblib")
    scaler = joblib.load("scaler_type2_diabetes.joblib")
    return model, scaler

model, scaler = load_artifacts()

# Feature engineering helper (matches Diabetes_Predictor.py exactly)
def build_features(preg, gluc, bp, skin, ins, bmi, dpf, age):
    df_in = pd.DataFrame([{
        "Pregnancies": preg,
        "Glucose": gluc,
        "BloodPressure": bp,
        "SkinThickness": skin,
        "Insulin": ins,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age
    }])
    df_in["Glucose_BMI"] = df_in["Glucose"] * df_in["BMI"]
    df_in["Age_BMI"] = df_in["Age"] * df_in["BMI"]
    df_in["Glucose_Age"] = df_in["Glucose"] * df_in["Age"]
    df_in["BMI_Age_Ratio"] = df_in["BMI"] / df_in["Age"]
    df_in["Glucose_Insulin"] = df_in["Glucose"] * df_in["Insulin"]
    df_in["BMI_Squared"] = df_in["BMI"] ** 2
    df_in["Age_Squared"] = df_in["Age"] ** 2
    df_in["Preg_Age"] = df_in["Pregnancies"] * df_in["Age"]
    df_in["Glucose_per_Age"] = df_in["Glucose"] / df_in["Age"]
    df_in["BMI_Insulin"] = df_in["BMI"] * df_in["Insulin"]
    df_in["BP_BMI"] = df_in["BloodPressure"] * df_in["BMI"]
    df_in["Age_Group"] = (df_in["Age"] > 50).astype(int)
    return df_in

# ------------------------------------------------------------
# SIDEBAR: SETTINGS & PRESETS
# ------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Controls")
    threshold = st.slider(
        "Classification Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.295,
        step=0.005,
        help="Optimal threshold found during training (maximizes Recall & F1)."
    )
    st.caption("Default **0.295** matches `SMOTE + LR(neutral)` from your training run.")

    st.divider()
    st.subheader("Quick Patient Presets")
    if "preset" not in st.session_state:
        st.session_state.preset = {
            "preg": 1, "gluc": 120.0, "bp": 70.0, "skin": 20.0,
            "ins": 80.0, "bmi": 28.0, "dpf": 0.460, "age": 22
        }

    c1, c2, c3 = st.columns(3)
    if c1.button("Low", use_container_width=True):
        st.session_state.preset = {
            "preg": 1, "gluc": 89.0, "bp": 66.0, "skin": 23.0,
            "ins": 94.0, "bmi": 22.4, "dpf": 0.167, "age": 21
        }
    if c2.button("Mid", use_container_width=True):
        st.session_state.preset = {
            "preg": 3, "gluc": 126.0, "bp": 74.0, "skin": 28.0,
            "ins": 125.0, "bmi": 31.2, "dpf": 0.480, "age": 36
        }
    if c3.button("High", use_container_width=True):
        st.session_state.preset = {
            "preg": 6, "gluc": 168.0, "bp": 84.0, "skin": 35.0,
            "ins": 195.0, "bmi": 37.8, "dpf": 0.785, "age": 52
        }

    st.divider()
    st.caption("⚠️ Educational / portfolio tool trained on the Pima Indians Diabetes dataset. Not a medical diagnosis.")

# ------------------------------------------------------------
# MAIN HEADER
# ------------------------------------------------------------
st.title("🩺 Type 2 Diabetes Prediction Dashboard")
st.caption("Stacking Ensemble: **SVM + XGBoost + Extra Trees** → Logistic Regression Meta-Learner (20 Features)")

tab1, tab2, tab3 = st.tabs([
    "🔮 Live Risk Predictor",
    "📊 Model Performance & Plots",
    "⚙️ 12-Step Pipeline"
])

# ------------------------------------------------------------
# TAB 1: LIVE RISK PREDICTOR
# ------------------------------------------------------------
with tab1:
    p = st.session_state.preset
    col_l, col_r = st.columns(2)

    with col_l:
        pregnancies = st.number_input("Pregnancies", 0, 20, int(p["preg"]))
        glucose = st.number_input("Glucose (mg/dL)", 1.0, 300.0, float(p["gluc"]))
        blood_pressure = st.number_input("Blood Pressure (mm Hg)", 1.0, 150.0, float(p["bp"]))
        skin_thickness = st.number_input("Skin Thickness (mm)", 1.0, 100.0, float(p["skin"]))

    with col_r:
        insulin = st.number_input("Insulin (μU/mL)", 1.0, 900.0, float(p["ins"]))
        bmi = st.number_input("BMI (kg/m²)", 1.0, 70.0, float(p["bmi"]))
        dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, float(p["dpf"]), format="%.3f")
        age = st.number_input("Age (years)", 1, 120, int(p["age"]))

    if st.button("Predict Diabetes Risk", type="primary", use_container_width=True):
        df_in = build_features(
            pregnancies, glucose, blood_pressure, skin_thickness,
            insulin, bmi, dpf, age
        )
        X_scaled = scaler.transform(df_in)

        stack_prob = float(model.predict_proba(X_scaled)[0][1])
        pred = 1 if stack_prob >= threshold else 0

        # Individual base model probabilities
        svm_prob = float(model.named_estimators_["svm"].predict_proba(X_scaled)[0][1])
        xgb_prob = float(model.named_estimators_["xgb"].predict_proba(X_scaled)[0][1])
        et_prob = float(model.named_estimators_["et"].predict_proba(X_scaled)[0][1])

        st.divider()
        res_col1, res_col2 = st.columns([1, 2])
        with res_col1:
            st.metric("Stacking Ensemble Probability", f"{stack_prob * 100:.2f}%")
            st.progress(min(max(stack_prob, 0.0), 1.0))
        with res_col2:
            if pred == 1:
                st.error(f"**High Risk — Type 2 Diabetes Detected** (Probability {stack_prob*100:.1f}% ≥ threshold {threshold:.3f})")
            else:
                st.success(f"**Low Risk — No Type 2 Diabetes Detected** (Probability {stack_prob*100:.1f}% < threshold {threshold:.3f})")

        st.subheader("Base Model Breakdown")
        m1, m2, m3 = st.columns(3)
        m1.metric("SVM (RBF)", f"{svm_prob * 100:.2f}%")
        m2.metric("XGBoost", f"{xgb_prob * 100:.2f}%")
        m3.metric("Extra Trees", f"{et_prob * 100:.2f}%")

        st.bar_chart(pd.DataFrame({
            "Model": ["SVM", "XGBoost", "Extra Trees", "Stacking Ensemble"],
            "Probability (%)": [svm_prob * 100, xgb_prob * 100, et_prob * 100, stack_prob * 100]
        }).set_index("Model"))

        with st.expander("View Engineered Features (20 total)"):
            st.dataframe(df_in.T.rename(columns={0: "Value"}))

# ------------------------------------------------------------
# TAB 2: MODEL PERFORMANCE & SAVED PLOTS
# ------------------------------------------------------------
with tab2:
    st.subheader("Final Stacking Ensemble Metrics (Test Set, n = 154)")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Accuracy", "77.27%", "-0.03% vs base")
    k2.metric("Recall", "83.33%", "+3.73% vs base")
    k3.metric("F1 Score", "0.7200", "+0.009 vs base")
    k4.metric("Precision", "63.38%", "-0.82% vs base")
    k5.metric("ROC-AUC", "0.8370")

    st.divider()
    st.subheader("Model Comparison")
    comp_df = pd.DataFrame({
        "Model": ["SVM", "XGBoost", "Extra Trees", "Stacking (SMOTE + LR)"],
        "Accuracy": [0.7338, 0.7987, 0.7857, 0.7727],
        "Recall": [0.5556, 0.7778, 0.7593, 0.8333],
        "F1 Score": [0.5941, 0.7304, 0.7130, 0.7200],
        "ROC-AUC": [0.8170, 0.8340, 0.8360, 0.8370]
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Saved Evaluation Plots")
    col_a, col_b = st.columns(2)
    with col_a:
        if os.path.exists("roc_curves.png"):
            st.image("roc_curves.png", caption="ROC Curves — Base Models vs Stacking Ensemble", use_container_width=True)
        else:
            st.info("Run `Diabetes_Predictor.py` to generate `roc_curves.png`.")
    with col_b:
        if os.path.exists("cm_stacking.png"):
            st.image("cm_stacking.png", caption="Stacking Ensemble Confusion Matrix (TN=74, FP=26, FN=9, TP=45)", use_container_width=True)
        else:
            st.info("Run `Diabetes_Predictor.py` to generate `cm_stacking.png`.")

    with st.expander("View Base Model Confusion Matrices"):
        c_svm, c_xgb, c_et = st.columns(3)
        if os.path.exists("cm_svm.png"):
            c_svm.image("cm_svm.png", caption="SVM", use_container_width=True)
        if os.path.exists("cm_xgboost.png"):
            c_xgb.image("cm_xgboost.png", caption="XGBoost", use_container_width=True)
        if os.path.exists("cm_et.png"):
            c_et.image("cm_et.png", caption="Extra Trees", use_container_width=True)

# ------------------------------------------------------------
# TAB 3: 12-STEP PIPELINE
# ------------------------------------------------------------
with tab3:
    st.subheader("Project Workflow")
    steps = [
        ("1. Load Dataset", "Pima Indians Diabetes dataset (768 rows × 9 columns)."),
        ("2. Handle Missing Values", "Replace invalid `0` values in Glucose, BloodPressure, SkinThickness, Insulin, and BMI with median values."),
        ("3. Feature Engineering", "Create 12 interaction & ratio features (e.g., `Glucose_BMI`, `Age_BMI`, `Glucose_Insulin`, `Age_Group`) for 20 total features."),
        ("4. Train–Test Split", "80/20 stratified split (`random_state=42`)."),
        ("5. Feature Scaling", "Fit `StandardScaler` on training features and transform test features."),
        ("6. Class Balancing (SMOTE)", "Oversample the minority class in the training set (`[400, 400]`)."),
        ("7. Hyperparameter Tuning", "Tune **SVM**, **XGBoost**, and **Extra Trees** using `RandomizedSearchCV` with 5-fold `StratifiedKFold`."),
        ("8. Build Stacking Ensemble", "Test 6 stacking configurations with `LogisticRegression` meta-learners."),
        ("9. Threshold Optimization", "Search thresholds to maximize Accuracy while maintaining Recall ≥ 0.796 and F1 ≥ 0.711 (selected `t = 0.295`)."),
        ("10. Evaluation", "Compute Accuracy, Recall, Precision, F1, Specificity, and ROC-AUC."),
        ("11. Save Artifacts", "Persist `stacking_diabetes_model.joblib`, `scaler_type2_diabetes.joblib`, and `results.txt`."),
        ("12. Visualizations", "Save confusion matrices for all models and the combined ROC curve plot.")
    ]
    for title, desc in steps:
        st.markdown(f"**{title}** — {desc}")
