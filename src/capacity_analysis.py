
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]

# Load cleaned admissions data
df = pd.read_csv(
    BASE_DIR / "data" / "processed" / "admissions_cleaned.csv"
)

# Check length of stay
df["length_of_stay"] = pd.to_numeric(
    df["length_of_stay"],
    errors="coerce"
)

valid_los = df[
    df["length_of_stay"].notna()
    & (df["length_of_stay"] >= 0)
]

print("LENGTH OF STAY ANALYSIS")
print("-----------------------")
print("Total admission records:", len(df))
print("Valid LOS records:", len(valid_los))
print("Missing/invalid LOS records:",
      len(df) - len(valid_los))

print("\nLength of stay summary:")
print(valid_los["length_of_stay"].describe())

print("\nAverage LOS:",
      round(valid_los["length_of_stay"].mean(), 2),
      "days")

print("Median LOS:",
      round(valid_los["length_of_stay"].median(), 2),
      "days")
