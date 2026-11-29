import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Cell-Site Fault Predictor", page_icon="📡", layout="centered")


@st.cache_resource
def load_artifact():
    """Load the model, the feature list and the threshold saved in the notebook."""
    return joblib.load("fault_model.joblib")


art = load_artifact()
model, FEATURES, THRESHOLD = art["model"], art["features"], art["threshold"]
CATS = art["categories"]
LOW, HIGH = art["risk_bands"]["low_below"], art["risk_bands"]["high_from"]

st.title("📡 Cell-Site Fault Predictor")
st.write("Enter the characteristics of a cell site to estimate the probability of a **fault next month**. "
         "Rwanda Polytechnic - Tumba College | GENML801 LU3 | NIRERE Claudette (26RP01363)")

st.subheader("Site information")
col1, col2 = st.columns(2)
with col1:
    district = st.selectbox("District", CATS["district"])
    technology = st.selectbox("Technology", ["2G", "3G", "4G"], index=2)
    vendor = st.selectbox("Vendor", CATS["vendor"])
    backup_power = st.selectbox("Backup power", CATS["backup_power"])
    site_age_years = st.slider("Site age (years)", 0.0, 40.0, 7.0, 0.5)
with col2:
    users = st.number_input("Users connected", min_value=0, max_value=100000, value=1500, step=100)
    traffic_gb_day = st.number_input("Traffic (GB/day)", min_value=0.0, max_value=20000.0, value=500.0, step=10.0)
    avg_signal_dbm = st.slider("Average signal (dBm)", -120.0, -40.0, -85.0, 0.5)
    temperature_c = st.slider("Temperature (°C)", -10.0, 60.0, 28.0, 0.5)
    power_outages_month = st.number_input("Power outages per month", min_value=0, max_value=60, value=2, step=1)

if st.button("Predict fault risk", type="primary"):
    row = pd.DataFrame([{
        "district": district, "technology": technology, "vendor": vendor, "backup_power": backup_power,
        "users": users, "traffic_gb_day": traffic_gb_day, "avg_signal_dbm": avg_signal_dbm,
        "temperature_c": temperature_c, "power_outages_month": power_outages_month,
        "site_age_years": site_age_years,
    }])[FEATURES]
    prob = float(model.predict_proba(row)[0, 1])

    st.subheader("Result")
    st.metric("Fault probability next month", f"{prob:.1%}")
    st.progress(min(max(prob, 0.0), 1.0))

    if prob >= HIGH:
        st.error("🔴 HIGH risk - schedule a preventive maintenance visit this week: check power, backup and cooling.")
    elif prob >= LOW:
        st.warning("🟠 MEDIUM risk - include this site in the next maintenance round and monitor power outages.")
    else:
        st.success("🟢 LOW risk - routine maintenance only; no urgent action needed.")

    decision = "FAULT EXPECTED" if prob >= THRESHOLD else "no fault expected"
    st.caption(f"Model decision at threshold {THRESHOLD:.2f}: {decision}. "
               "This is a decision-support tool: it does not replace the engineer's judgement.")
