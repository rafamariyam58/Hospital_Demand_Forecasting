
from pathlib import Path
import pandas as pd

# Load weekly dataset
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "weekly_hospital_demand.csv"

df = pd.read_csv(DATA_PATH)
df["week_start"] = pd.to_datetime(df["week_start"])

print("WEEKLY DATA VALIDATION")
print("=" * 45)

# 1. Basic information
print("\n1. Dataset dimensions:")
print(df.shape)

# 2. Check hospitals
print("\n2. Hospital distribution:")
print(df["hospital"].value_counts())

# 3. Check number of weeks
print("\n3. Number of unique weeks:")
print(df["week_start"].nunique())

# 4. Check duplicate hospital-week combinations
print("\n4. Duplicate hospital-week records:")
print(df.duplicated(["week_start", "hospital"]).sum())

# 5. Check zero-demand weeks
demand_columns = [
    "opd_visits",
    "admissions",
    "lab_tests",
    "original_billing_revenue",
    "adjusted_billing_revenue"
]

print("\n5. Zero-demand observations:")
for column in demand_columns:
    print(f"{column}: {(df[column] == 0).sum()}")

# 6. Summary statistics
print("\n6. Summary statistics:")
print(df[demand_columns].describe().round(2))

# 7. Hospital-wise averages
print("\n7. Average weekly demand by hospital:")
print(
    df.groupby("hospital")[demand_columns]
    .mean()
    .round(2)
)

# 8. Check missing values
print("\n8. Missing values:")
print(df.isnull().sum())

# 9. Check date range
print("\n9. Date range:")
print(df["week_start"].min(), "to", df["week_start"].max())

print("\nValidation completed!")

print("\nINJECTED BILLING OUTLIER CHECK")
print("Total injected outliers:", df["injected_outlier_count"].sum())
print(
    "Weeks affected:",
    (df["injected_outlier_count"] > 0).sum()
)

print("\nBILLING OUTLIER AND ADJUSTMENT CHECK")
print("=" * 45)

print(
    "Total injected outliers:",
    df["injected_outlier_count"].sum()
)

print(
    "Total original billing revenue:",
    round(df["original_billing_revenue"].sum(), 2)
)

print(
    "Total adjusted billing revenue:",
    round(df["adjusted_billing_revenue"].sum(), 2)
)

print(
    "Revenue difference:",
    round(
        df["original_billing_revenue"].sum()
        - df["adjusted_billing_revenue"].sum(),
        2
    )
)