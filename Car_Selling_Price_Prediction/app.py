"""
Car Selling Price Prediction - Streamlit Web Application
Run with: .venv/Scripts/streamlit.exe run app.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚗",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ── Paths ─────────────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "best_model_pipeline.joblib")
META_PATH  = os.path.join(os.path.dirname(__file__), "models", "feature_meta.joblib")

# ── Load Model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    pipeline = joblib.load(MODEL_PATH)
    meta     = joblib.load(META_PATH)
    return pipeline, meta

try:
    pipeline, meta = load_model()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🚗 Car Selling Price Predictor")
st.markdown(
    "Predict the **selling price** of a used car based on its features. "
    "This app uses a Machine Learning model trained on real car sales data."
)
st.divider()

if not model_loaded:
    st.error(
        "Model file not found. Please run the analysis notebook or "
        "`notebooks/analysis_runner.py` first to generate the model."
    )
    st.stop()

# ── Sidebar: Model Info ───────────────────────────────────────────────────────
with st.sidebar:
    st.header("Model Information")
    st.metric("Model Type", meta["best_model_name"])
    st.metric("R² Score",   f"{meta['metrics']['R2']:.4f}")
    st.metric("RMSE",       f"{meta['metrics']['RMSE']:.4f} Lakhs")
    st.metric("MAE",        f"{meta['metrics']['MAE']:.4f} Lakhs")
    st.markdown("---")
    st.caption(
        "R² = 0.75 means the model explains 75% of the variation "
        "in car selling prices."
    )
    st.markdown("---")
    st.markdown("**ShadowFox Internship Project**")
    st.caption("Car Selling Price Prediction")

# ── Input Form ────────────────────────────────────────────────────────────────
st.subheader("Enter Car Details")

col1, col2 = st.columns(2)

with col1:
    year = st.number_input(
        "Year of Manufacture",
        min_value=2000,
        max_value=2025,
        value=2015,
        step=1,
        help="The year the car was manufactured.",
    )

    present_price = st.number_input(
        "Present Price (Rs. Lakhs)",
        min_value=0.1,
        max_value=100.0,
        value=6.0,
        step=0.1,
        format="%.2f",
        help="Current ex-showroom price of the car model.",
    )

    kms_driven = st.number_input(
        "Kms Driven",
        min_value=0,
        max_value=600000,
        value=30000,
        step=1000,
        help="Total kilometers driven by the car.",
    )

    owner = st.selectbox(
        "Number of Previous Owners",
        options=[0, 1, 3],
        format_func=lambda x: {0: "0 — First Owner", 1: "1 — Second Owner", 3: "3+ Owners"}[x],
        help="How many people owned this car before.",
    )

with col2:
    fuel_type = st.selectbox(
        "Fuel Type",
        options=["Petrol", "Diesel", "CNG"],
        help="Type of fuel the car uses.",
    )

    seller_type = st.selectbox(
        "Seller Type",
        options=["Dealer", "Individual"],
        help="Who is selling the car.",
    )

    transmission = st.selectbox(
        "Transmission",
        options=["Manual", "Automatic"],
        help="Type of gearbox.",
    )

# ── Prediction ────────────────────────────────────────────────────────────────
st.divider()

if st.button("Predict Selling Price", type="primary", use_container_width=True):
    # Build input dataframe — feature names and types must exactly match the
    # trained pipeline (Year is used directly; no Car_Age engineering).
    input_data = pd.DataFrame([{
        "Year":          year,
        "Present_Price": present_price,
        "Kms_Driven":    kms_driven,
        "Fuel_Type":     fuel_type,
        "Seller_Type":   seller_type,
        "Transmission":  transmission,
        "Owner":         owner,
    }])

    try:
        predicted_price = pipeline.predict(input_data)[0]
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.stop()

    # Clamp to a sensible minimum
    predicted_price = max(predicted_price, 0.01)

    # Display result
    st.success(f"### Predicted Selling Price: Rs. {predicted_price:.2f} Lakhs")

    # Show input summary
    with st.expander("Input Summary"):
        summary = {
            "Year of Manufacture": year,
            "Present Price":       f"Rs. {present_price:.2f} Lakhs",
            "Kms Driven":          f"{kms_driven:,} km",
            "Fuel Type":           fuel_type,
            "Seller Type":         seller_type,
            "Transmission":        transmission,
            "Previous Owners":     owner,
        }
        for k, v in summary.items():
            st.write(f"**{k}:** {v}")

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Note: Predictions are estimates based on historical data. "
    "Actual selling prices may vary depending on the car's condition, "
    "location, and market conditions."
)
