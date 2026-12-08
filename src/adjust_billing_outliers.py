from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

# Load flagged billing data
billing = pd.read_csv(DATA_DIR / "billing_flagged.csv")

# Keep an unchanged copy
billing["original_revenue"] = billing["revenue"]

# Calculate median revenue by hospital and service type,
# excluding intentionally injected outliers
normal_transactions = billing[
    billing["injected_outlier"] == False
]

median_revenue = normal_transactions.groupby(
    ["hospital", "service_type"]
)["revenue"].median()

# Replace only the injected outlier values
for index, row in billing[billing["injected_outlier"]].iterrows():

    replacement = median_revenue.loc[
        (row["hospital"], row["service_type"])
    ]

    billing.loc[index, "revenue"] = replacement

# Save adjusted dataset
output_path = DATA_DIR / "billing_adjusted.csv"
billing.to_csv(output_path, index=False)

# Display results
print("BILLING OUTLIER ADJUSTMENT")
print("=" * 45)

print("Total transactions:", len(billing))
print("Adjusted transactions:", billing["injected_outlier"].sum())

print("\nAdjusted transaction examples:")
print(
    billing.loc[
        billing["injected_outlier"],
        [
            "bill_id",
            "hospital",
            "service_type",
            "original_revenue",
            "revenue"
        ]
    ].head(10).to_string(index=False)
)

print("\nSaved to:", output_path)