import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("dataset/Telco-Customer-Churn.csv")

# Display first 5 rows
print("\nFirst 5 Rows:")
print(df.head())

# Dataset Information
print("\nDataset Information:")
print(df.info())

# Dataset Shape
print("\nDataset Shape:")
print(df.shape)

# Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate Values
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Churn Distribution
print("\nChurn Distribution:")
print(df["Churn"].value_counts())

# Churn Visualization
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.savefig("churn_distribution.png")
plt.show()