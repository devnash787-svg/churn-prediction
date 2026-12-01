from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from churn_utils import FEATURE_COLUMNS, add_features

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "churn_model.joblib"

LOW_CUTOFF = 0.30
HIGH_CUTOFF = 0.60

st.set_page_config(page_title="Customer Churn Risk", page_icon="📉")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

st.title("📉 Customer Churn Risk Predictor")
st.write(
    "Enter a customer's details and the model returns a **churn risk score**. "
    "The model is trained on IBM's public Telco sample dataset (7,032 customers)."
)

with st.form("customer_form"):
    st.subheader("Customer details")

    col1, col2 = st.columns(2)
    with col1:
        tenure = st.slider("Tenure (months)", min_value=1, max_value=72, value=12)
        monthly = st.number_input(
            "Monthly charges (USD)", min_value=18.0, max_value=119.0, value=70.0, step=0.5
        )
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        payment = st.selectbox(
            "Payment method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    with col2:
        senior = st.selectbox("Senior citizen", ["No", "Yes"])
        partner = st.selectbox("Has partner", ["No", "Yes"])
        dependents = st.selectbox("Has dependents", ["No", "Yes"])
        phone = st.selectbox("Phone service", ["Yes", "No"])
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])

    st.subheader("Add-on services")
    st.caption(
        "If Phone service is 'No' or Internet service is 'No', the related options below "
        "are automatically treated as 'No phone service' / 'No internet service'."
    )
    c3, c4 = st.columns(2)
    with c3:
        multiple = st.selectbox("Multiple lines", ["No", "Yes"])
        security = st.selectbox("Online security", ["No", "Yes"])
        backup = st.selectbox("Online backup", ["No", "Yes"])
    with c4:
        protection = st.selectbox("Device protection", ["No", "Yes"])
        support = st.selectbox("Tech support", ["No", "Yes"])
        tv = st.selectbox("Streaming TV", ["No", "Yes"])
        movies = st.selectbox("Streaming movies", ["No", "Yes"])

    submitted = st.form_submit_button("Predict churn risk")

if submitted:
    no_net = "No internet service"
    has_net = internet != "No"

    row = {
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "PhoneService": phone,
        "MultipleLines": multiple if phone == "Yes" else "No phone service",
        "InternetService": internet,
        "OnlineSecurity": security if has_net else no_net,
        "OnlineBackup": backup if has_net else no_net,
        "DeviceProtection": protection if has_net else no_net,
        "TechSupport": support if has_net else no_net,
        "StreamingTV": tv if has_net else no_net,
        "StreamingMovies": movies if has_net else no_net,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "tenure": tenure,
        "MonthlyCharges": monthly,
    }

    data = add_features(pd.DataFrame([row]))
    score = float(model.predict_proba(data[FEATURE_COLUMNS])[0, 1])

    st.subheader("Result")
    st.metric("Churn risk score", f"{score * 100:.1f}%")
    st.progress(min(max(score, 0.0), 1.0))

    if score >= HIGH_CUTOFF:
        st.error("High risk: this customer is more likely to churn than most.")
    elif score >= LOW_CUTOFF:
        st.warning("Medium risk.")
    else:
        st.success("Low risk.")

st.divider()
st.caption(
    "Important: this score is not a true probability. The model was trained with "
    "class_weight='balanced' to pay more attention to churners, so its scores run higher "
    "than real probabilities. Use it to rank customers by risk, not to claim that 'x% of "
    "customers will leave'. "
    "The data is IBM's fictional sample dataset, not a real company. "
    "Patterns shown are associations, not causes."
)