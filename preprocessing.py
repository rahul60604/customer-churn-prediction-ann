import pandas as pd

# Load dataset
df = pd.read_csv("dataset/Telco-Customer-Churn.csv")

# Remove customerID
df.drop("customerID", axis=1, inplace=True)

# Convert TotalCharges into numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Check missing values
print("Missing Values Before Cleaning:")
print(df.isnull().sum())

# Fill missing values
df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

# Encode target variable
df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

# One hot encoding
df = pd.get_dummies(
    df,
    drop_first=True,
    dtype=int
)

# Save processed dataset
df.to_csv("dataset/processed_data.csv", index=False)

print("\nPreprocessing Completed!")
print("Final Dataset Shape:", df.shape)

print("\nFirst 5 Rows:")
print(df.head())