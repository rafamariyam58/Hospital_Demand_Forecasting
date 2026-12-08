
from pathlib import Path
import pandas as pd

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "billing_cleaned.csv"

# Load cleaned billing data
df = pd.read_csv(DATA_PATH)
df["billing_date"] = pd.to_datetime(df["billing_date"])

print("BILLING OUTLIER INVESTIGATION")
print("=" * 50)

# 1. Overall revenue distribution
print("\n1. Revenue summary:")
print(df["revenue"].describe().round(2))

# 2. Highest individual billing transactions
print("\n2. Top 20 individual billing transactions:")
print(
    df.nlargest(20, "revenue")[
        ["billing_date", "hospital", "service_type", "revenue"]
    ].to_string(index=False)
)

# 3. Identify extreme transactions using the IQR method
q1 = df["revenue"].quantile(0.25)
q3 = df["revenue"].quantile(0.75)
iqr = q3 - q1

upper_limit = q3 + 1.5 * iqr

outliers = df[df["revenue"] > upper_limit]

print("\n3. IQR outlier analysis:")
print(f"Q1: ₹{q1:.2f}")
print(f"Q3: ₹{q3:.2f}")
print(f"IQR: ₹{iqr:.2f}")
print(f"Upper outlier limit: ₹{upper_limit:.2f}")
print(f"Number of high-value transactions: {len(outliers)}")

# 4. Highest weekly revenue by hospital
weekly_revenue = (
    df.assign(
        week_start=df["billing_date"]
        - pd.to_timedelta(
            (df["billing_date"].dt.day_of_week + 1) % 7,
            unit="D"
        )
    )
    .groupby(["week_start", "hospital"])["revenue"]
    .sum()
    .reset_index()
)

print("\n4. Top 10 hospital-week revenue totals:")
print(
    weekly_revenue.nlargest(10, "revenue").to_string(index=False)
)

# Additional investigation of extreme bills
print("\n5. Transactions above ₹10,000:")
extreme_bills = df[df["revenue"] > 10000]

print("Number of transactions:", len(extreme_bills))

print("\nTop 40 individual bills:")
print(
    df.nlargest(40, "revenue")[
        ["billing_date", "hospital", "service_type", "revenue"]
    ].to_string(index=False)
)

# 5. Save identified outliers for inspection
output_path = BASE_DIR / "data" / "processed" / "billing_outliers.csv"
outliers.to_csv(output_path, index=False)

print("\nOutlier records saved to:", output_path)
print("\nInvestigation completed!")
