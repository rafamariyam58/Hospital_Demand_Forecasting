from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]

file_path = (
    BASE_DIR / "outputs" / "final_13_week_forecasts.csv"
)

df = pd.read_csv(file_path)

df["week_start"] = pd.to_datetime(df["week_start"])

print("\nDATASET OVERVIEW")
print("----------------")
print("Shape:", df.shape)
print("Hospitals:", df["hospital"].nunique())
print("Variables:", df["variable"].nunique())
print("Combinations:", df.groupby(
    ["hospital", "variable"]
).ngroups)

print("\nFORECASTS PER COMBINATION")
print("-------------------------")
print(
    df.groupby(["hospital", "variable"]).size()
)

print("\nMISSING VALUES")
print("--------------")
print(df.isnull().sum())

print("\nDUPLICATE ROWS")
print("--------------")
print(df.duplicated().sum())

print("\nINTERVAL VALIDATION")
print("-------------------")
print(
    "Lower bound exceeds forecast:",
    (df["lower_95"] > df["forecast"]).sum()
)
print(
    "Forecast exceeds upper bound:",
    (df["forecast"] > df["upper_95"]).sum()
)

print("\nFORECAST SUMMARY")
print("----------------")
print(df[[
    "forecast", "lower_95", "upper_95"
]].describe())

print("\nVALIDATION COMPLETED")