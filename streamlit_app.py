import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉")

@st.cache_resource
def load_model():
    return joblib.load("churn_model.pkl")

model = load_model()

st.title("📉 Customer Churn Predictor")
st.write("Enter a customer's details to see whether they are likely to leave.")

tenure = st.slider("Tenure (months)", 0, 72, 12)
contract = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"])
monthly = st.number_input("Monthly charges", min_value=15.0, max_value=130.0, value=70.0, step=1.0)

if st.button("Predict"):
    data = pd.DataFrame({
        "tenure": [tenure],
        "MonthlyCharges": [monthly],
        "Contract": [contract],
    })
    prob = model.predict_proba(data)[0][1]

    if prob >= 0.5:
        st.error(f"Likely to leave (churn probability: {prob:.1%})")
    else:
        st.success(f"Likely to stay (churn probability: {prob:.1%})")
    st.progress(float(prob))