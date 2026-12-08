
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    BASE_DIR / "outputs" /
    "final_13_week_forecasts_calibrated.csv"
)

df["week_start"] = pd.to_datetime(df["week_start"])

print("\nCALIBRATED FORECAST VALIDATION")
print("--------------------------------")

print("Shape:", df.shape)

print(
    "Combinations:",
    df.groupby(["hospital", "variable"]).ngroups
)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

print(
    "\nLower bound above forecast:",
    (df["lower_95"] > df["forecast"]).sum()
)

print(
    "Upper bound below forecast:",
    (df["upper_95"] < df["forecast"]).sum()
)

print("\nForecast date range:")
print(df["week_start"].min(), "to", df["week_start"].max())

print("\nValidation completed.")
