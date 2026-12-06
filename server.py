
from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib

app = Flask(__name__)

# =====================================
# LOAD ANN WEIGHTS WITHOUT TENSORFLOW
# =====================================

weights = np.load("model/ann_weights.npz")

scaler = joblib.load("model/scaler.pkl")
features = joblib.load("model/features.pkl")

dense_count = len([k for k in weights.files if k.startswith("W")])

print("ANN weights loaded successfully!")


# =====================================
# ANN PREDICTION USING NUMPY
# =====================================

def predict_ann(input_scaled):

    x = np.asarray(input_scaled, dtype=np.float32)

    for i in range(dense_count):

        W = weights[f"W{i}"]
        b = weights[f"b{i}"]

        x = np.dot(x, W) + b

        # Hidden layers: ReLU
        if i < dense_count - 1:
            x = np.maximum(0, x)

        # Output layer: Sigmoid
        else:
            x = np.clip(x, -500, 500)
            x = 1 / (1 + np.exp(-x))

    return float(x[0][0])


# =====================================
# LOAD CUSTOMER DATASET
# =====================================

df = pd.read_csv("dataset/Telco-Customer-Churn.csv")


# =====================================
# DASHBOARD HOME PAGE
# =====================================

@app.route("/")
def home():

    total_customers = int(len(df))
    churned_customers = int((df["Churn"] == "Yes").sum())
    active_customers = int((df["Churn"] == "No").sum())

    churn_rate = float(
        round((churned_customers / total_customers) * 100, 2)
    )

    return render_template(
        "index.html",
        total_customers=total_customers,
        churned_customers=churned_customers,
        active_customers=active_customers,
        churn_rate=churn_rate
    )


# =====================================
# CUSTOMER CHURN PREDICTION API
# =====================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.get_json()

        customer = {

            "gender": data["gender"],
            "SeniorCitizen": int(data["SeniorCitizen"]),
            "Partner": data["Partner"],
            "Dependents": data["Dependents"],
            "tenure": int(data["tenure"]),
            "PhoneService": data["PhoneService"],

            "MultipleLines": (
                "No phone service"
                if data["PhoneService"] == "No"
                else "No"
            ),

            "InternetService": data["InternetService"],

            "OnlineSecurity": (
                "No internet service"
                if data["InternetService"] == "No"
                else "No"
            ),

            "OnlineBackup": (
                "No internet service"
                if data["InternetService"] == "No"
                else "No"
            ),

            "DeviceProtection": (
                "No internet service"
                if data["InternetService"] == "No"
                else "No"
            ),

            "TechSupport": (
                "No internet service"
                if data["InternetService"] == "No"
                else "No"
            ),

            "StreamingTV": (
                "No internet service"
                if data["InternetService"] == "No"
                else "No"
            ),

            "StreamingMovies": (
                "No internet service"
                if data["InternetService"] == "No"
                else "No"
            ),

            "Contract": data["Contract"],
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": float(data["MonthlyCharges"]),
            "TotalCharges": float(data["TotalCharges"])
        }

        # FEATURE ENCODING

        encoded_customer = {
            feature: 0 for feature in features
        }

        numeric_features = [
            "SeniorCitizen",
            "tenure",
            "MonthlyCharges",
            "TotalCharges"
        ]

        for feature in numeric_features:
            encoded_customer[feature] = customer[feature]

        categorical_features = [
            "gender",
            "Partner",
            "Dependents",
            "PhoneService",
            "MultipleLines",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
            "Contract",
            "PaperlessBilling",
            "PaymentMethod"
        ]

        for feature in categorical_features:

            column_name = f"{feature}_{customer[feature]}"

            if column_name in encoded_customer:
                encoded_customer[column_name] = 1

        input_df = pd.DataFrame(
            [encoded_customer],
            columns=features
        )

        # FEATURE SCALING

        input_scaled = scaler.transform(input_df)

        # NUMPY ANN PREDICTION

        probability = predict_ann(input_scaled)

        # CHURN CLASSIFICATION

        threshold = 0.35

        if probability >= threshold:
            prediction = "Likely to Churn"
        else:
            prediction = "Likely to Stay"

        # RISK CLASSIFICATION

        if probability < 0.25:
            risk = "Low"
        elif probability < 0.60:
            risk = "Medium"
        else:
            risk = "High"

        return jsonify({
            "prediction": prediction,
            "probability": round(probability * 100, 2),
            "risk": risk
        })

    except Exception as e:

        print("Prediction Error:", str(e))

        return jsonify({
            "error": str(e)
        }), 400


# =====================================
# RUN FLASK APPLICATION
# =====================================

if __name__ == "__main__":
    app.run(debug=False, port=5000)
