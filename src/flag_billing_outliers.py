from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

# Load cleaned billing data
billing = pd.read_csv(
    BASE_DIR / "data" / "processed" / "billing_cleaned.csv"
)

# Load the list of intentionally injected outliers
outliers = pd.read_csv(
    BASE_DIR / "data" / "raw" / "injected_billing_outliers.csv"
)

# Flag the identified transactions
billing["injected_outlier"] = billing["bill_id"].isin(
    outliers["bill_id"]
)

# Save a separate flagged dataset
output_path = (
    BASE_DIR / "data" / "processed" / "billing_flagged.csv"
)

billing.to_csv(output_path, index=False)

print("BILLING OUTLIER FLAGGING")
print("=" * 40)
print("Total transactions:", len(billing))
print("Flagged transactions:", billing["injected_outlier"].sum())
print("Unflagged transactions:", (~billing["injected_outlier"]).sum())
print("Saved to:", output_path)

print("\nINJECTED OUTLIER TRANSACTIONS")
print(
    billing.loc[
        billing["injected_outlier"],
        ["bill_id", "hospital", "billing_date", "service_type", "revenue"]
    ].to_string(index=False)
)