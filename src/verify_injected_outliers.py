
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

# Load the recorded injected outliers
outliers = pd.read_csv(
    BASE_DIR / "data" / "raw" / "injected_billing_outliers.csv"
)

# Load cleaned billing data
billing = pd.read_csv(
    BASE_DIR / "data" / "processed" / "billing_cleaned.csv"
)

# Match using bill_id
matched = outliers.merge(
    billing[["bill_id", "revenue"]],
    on="bill_id",
    how="inner"
)

print("INJECTED OUTLIER VERIFICATION")
print("=" * 45)

print("Originally injected:", len(outliers))
print("Remaining after cleaning:", len(matched))
print("Removed during cleaning:", len(outliers) - len(matched))

print("\nIdentified inflated transactions:")
print(matched.to_string(index=False))

print("\nVerification completed!")
