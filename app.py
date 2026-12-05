import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Prediction Using ANN")
st.write("Artificial Neural Network Based Customer Churn Prediction System")

st.success("ANN Model Loaded Successfully!")
# Load trained model and preprocessing files

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("model/churn_ann.keras")
    scaler = joblib.load("model/scaler.pkl")
    features = joblib.load("model/features.pkl")

    return model, scaler, features


model, scaler, features = load_model()
# Load customer dataset
df = pd.read_csv("dataset/Telco-Customer-Churn.csv")

# Calculate statistics
total_customers = len(df)
churned_customers = (df["Churn"] == "Yes").sum()
active_customers = (df["Churn"] == "No").sum()
churn_rate = (churned_customers / total_customers) * 100

# Dashboard Metrics
st.header("📈 Customer Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", total_customers)
col2.metric("Churned Customers", churned_customers)
col3.metric("Active Customers", active_customers)
col4.metric("Churn Rate", f"{churn_rate:.2f}%")