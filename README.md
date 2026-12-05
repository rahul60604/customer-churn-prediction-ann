# Customer Churn Prediction Using ANN

## Project Overview

Customer Churn Prediction Using ANN is a Deep Learning project that predicts whether a customer is likely to leave a company or continue using its services.

This project uses an Artificial Neural Network (ANN) model trained on the IBM Telco Customer Churn dataset.

The application provides an interactive dashboard where users can enter customer details and get churn predictions with probability and risk level.

## Objectives

- Predict customer churn using Artificial Neural Networks.
- Analyze customer information and behavior.
- Identify customers with high churn probability.
- Display customer statistics through an interactive dashboard.
- Help businesses understand customer retention.

## Technologies Used

- Python
- TensorFlow / Keras
- Artificial Neural Network (ANN)
- Pandas
- NumPy
- Scikit-learn
- Flask
- HTML
- CSS
- JavaScript
- Chart.js
- Matplotlib
- Seaborn

## Dataset

**Dataset:** IBM Telco Customer Churn

- Total Records: 7,043
- Total Features: 21
- Churned Customers: 1,869
- Active Customers: 5,174
- Churn Rate: 26.54%

## ANN Model Architecture

The model contains the following layers:

1. Input Layer
2. Dense Layer – 64 Neurons (ReLU)
3. Dropout Layer – 30%
4. Dense Layer – 32 Neurons (ReLU)
5. Dropout Layer – 20%
6. Dense Layer – 16 Neurons (ReLU)
7. Output Layer – 1 Neuron (Sigmoid)

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 78.35% |
| Precision | 60.12% |
| Recall | 54.81% |
| F1-Score | 57.34% |
| ROC-AUC | 83.75% |

*These metrics are from the original 0.5 classification threshold. The application currently uses a 0.35 threshold for prediction.*

## Features

- Interactive Customer Dashboard
- Total Customer Statistics
- Churn Distribution Visualization
- Customer Overview Chart
- Customer Churn Prediction
- Churn Probability Percentage
- Low, Medium and High Risk Classification
- ANN Model Integration with Flask

## Project Structure

```text
Customer-Churn-Prediction/
│
├── dataset/
│   ├── Telco-Customer-Churn.csv
│   └── processed_data.csv
│
├── model/
│   ├── churn_ann.keras
│   ├── scaler.pkl
│   ├── features.pkl
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── accuracy.png
│   └── loss.png
│
├── templates/
│   └── index.html
│
├── static/
│   ├── style.css
│   └── script.js
│
├── preprocessing.py
├── train_model.py
├── eda.py
├── server.py
├── app.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open Project Folder

```bash
cd Customer-Churn-Prediction
```

### 3. Create Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate Virtual Environment

Windows:

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run Flask Application

```bash
python server.py
```

### 7. Open in Browser

```text
http://127.0.0.1:5000/
```

## Prediction Output

The application provides:

- Prediction: Likely to Churn / Likely to Stay
- Churn Probability: Percentage
- Risk Level: Low / Medium / High

## Future Scope

- Improve ANN model performance.
- Add more customer information fields.
- Implement customer retention recommendations.
- Deploy the application online.
- Add advanced customer analytics.

## Conclusion

This project demonstrates how Artificial Neural Networks can be used for customer churn prediction. It combines Deep Learning with Flask and frontend technologies to create an interactive prediction system.

---

**Project:** Customer Churn Prediction Using ANN  
**Domain:** Artificial Intelligence and Deep Learning