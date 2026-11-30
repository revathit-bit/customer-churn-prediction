
import pandas as pd
import numpy as np
import joblib

# Load model bundle
bundle = joblib.load("customer_churn_model.pkl")

model = bundle["model"]
monthly_median = bundle["monthly_charge_median"]

# Load new customers
new_data = pd.read_csv("new_customers.csv")

# Preserve IDs
if "customerID" in new_data.columns:
    customer_ids = new_data["customerID"].copy()
else:
    customer_ids = pd.Series(range(1, len(new_data) + 1))

# Convert TotalCharges
new_data["TotalCharges"] = pd.to_numeric(
    new_data["TotalCharges"],
    errors="coerce"
)

# Feature engineering
new_data["TenureGroup"] = pd.cut(
    new_data["tenure"],
    bins=[-1, 12, 24, 48, 72],
    labels=["New", "Short", "Medium", "Long"]
)

new_data["SpendPerTenure"] = (
    new_data["TotalCharges"] /
    new_data["tenure"].replace(0, np.nan)
)

service_columns = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies"
]

new_data["ServiceCount"] = (
    new_data[service_columns] == "Yes"
).sum(axis=1)

new_data["AnnualizedSpend"] = (
    new_data["MonthlyCharges"] * 12
)

new_data["HighMonthlyCharge"] = (
    new_data["MonthlyCharges"] > monthly_median
).astype(int)

# Remove target and customer ID
X_new = new_data.drop(
    columns=["customerID", "Churn"],
    errors="ignore"
)

# Predict
predictions = model.predict(X_new)

probabilities = model.predict_proba(X_new)[:, 1]

# Save predictions
results = pd.DataFrame({
    "customerID": customer_ids,
    "Predicted_Churn": [
        "Yes" if p == 1 else "No"
        for p in predictions
    ],
    "Churn_Probability": probabilities
})

results.to_csv(
    "predictions.csv",
    index=False
)

print("Predictions saved successfully!")
print(results.head())
