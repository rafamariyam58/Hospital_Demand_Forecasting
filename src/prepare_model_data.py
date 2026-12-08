
from pathlib import Path
import pandas as pd

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

# Load weekly dataset
df = pd.read_csv(DATA_DIR / "weekly_hospital_demand.csv")

df["week_start"] = pd.to_datetime(df["week_start"])

# Exclude the incomplete final week
df = df[df["week_start"] < "2025-12-28"].copy()

# Select the four main forecasting variables
model_columns = [
    "week_start",
    "hospital",
    "opd_visits",
    "admissions",
    "lab_tests",
    "adjusted_billing_revenue"
]

model_df = df[model_columns].copy()

# Sort chronologically
model_df = model_df.sort_values(
    ["hospital", "week_start"]
).reset_index(drop=True)

# Save model-ready dataset
output_path = DATA_DIR / "weekly_model_data.csv"
model_df.to_csv(output_path, index=False)

# Display validation information
print("MODEL-READY DATASET")
print("-------------------")

print("Dataset shape:", model_df.shape)
print("Hospitals:", model_df["hospital"].nunique())
print("Weeks:", model_df["week_start"].nunique())

print("\nObservations per hospital:")
print(model_df.groupby("hospital").size())

print("\nDate range:")
print(model_df["week_start"].min(), "to", model_df["week_start"].max())

print("\nMissing values:")
print(model_df.isnull().sum())

print("\nSaved to:", output_path)
