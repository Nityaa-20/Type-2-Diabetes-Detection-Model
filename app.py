import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Type 2 Diabetes Predictor", page_icon="🩺", layout="centered")

@st.cache_resource
def load_artifacts():
    model = joblib.load("stacking_diabetes_model.joblib")
    scaler = joblib.load("scaler_type2_diabetes.joblib")
    return model, scaler

model, scaler = load_artifacts()

st.title("🩺 Type 2 Diabetes Prediction")
st.caption("Stacking Ensemble: SVM + XGBoost + Extra Trees (20 Features)")

# Default threshold — update this to match best_t printed in your results.txt
default_threshold = 0.50
with st.sidebar:
    st.header("Settings")
    threshold = st.slider(
        "Classification Threshold",
        min_value=0.10, max_value=0.90,
        value=default_threshold, step=0.01,
        help="Lower threshold increases Recall (catches more positive cases)."
    )

col1, col2 = st.columns(2)
with col1:
    pregnancies = st.number_input("Pregnancies", 0, 20, 1)
    glucose = st.number_input("Glucose (mg/dL)", 1.0, 300.0, 120.0)
    blood_pressure = st.number_input("Blood Pressure (mm Hg)", 1.0, 150.0, 70.0)
    skin_thickness = st.number_input("Skin Thickness (mm)", 1.0, 100.0, 20.0)

with col2:
    insulin = st.number_input("Insulin (μU/mL)", 1.0, 900.0, 80.0)
    bmi = st.number_input("BMI (kg/m²)", 1.0, 70.0, 28.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.47, format="%.3f")
    age = st.number_input("Age (years)", 1, 120, 33)

if st.button("Predict Diabetes Risk", type="primary", use_container_width=True):
    # Base 8 features
    df_in = pd.DataFrame([{
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age
    }])

    # Exact 12 engineered features from your script (in exact column order)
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

    # Scale and predict
    X_scaled = scaler.transform(df_in)
    prob = float(model.predict_proba(X_scaled)[0][1])
    pred = 1 if prob >= threshold else 0

    st.divider()
    st.metric("Predicted Diabetes Probability", f"{prob * 100:.2f}%")
    if pred == 1:
        st.error(f"**High Risk:** Type 2 Diabetes Detected (threshold ≥ {threshold:.2f})")
    else:
        st.success(f"**Low Risk:** No Type 2 Diabetes Detected (threshold < {threshold:.2f})")
