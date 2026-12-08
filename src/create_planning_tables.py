
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"

df = pd.read_csv(
    OUTPUT_DIR / "final_13_week_forecasts_calibrated.csv"
)

df["week_start"] = pd.to_datetime(df["week_start"])

# --------------------------------------------------
# TABLE 1: WEEKLY PLANNING TABLE
# --------------------------------------------------

weekly_table = df.pivot(
    index=["hospital", "week_start"],
    columns="variable",
    values=[
        "forecast",
        "lower_80",
        "upper_80",
        "lower_95",
        "upper_95"
    ]
)

weekly_table.columns = [
    f"{measure}_{variable}"
    for measure, variable in weekly_table.columns
]

weekly_table = weekly_table.reset_index()

weekly_table = weekly_table.sort_values(
    ["hospital", "week_start"]
)

weekly_table.to_csv(
    OUTPUT_DIR / "weekly_planning_table.csv",
    index=False
)

# --------------------------------------------------
# TABLE 2: HOSPITAL-WISE SUMMARY
# --------------------------------------------------

summary = (
    df.groupby(["hospital", "variable"])
    .agg(
        average_weekly_forecast=("forecast", "mean"),
        minimum_weekly_forecast=("forecast", "min"),
        maximum_weekly_forecast=("forecast", "max"),

        average_lower_80=("lower_80", "mean"),
        average_upper_80=("upper_80", "mean"),

        average_lower_95=("lower_95", "mean"),
        average_upper_95=("upper_95", "mean")
    )
    .reset_index()
)

summary = summary.round(2)

summary.to_csv(
    OUTPUT_DIR / "hospital_planning_summary.csv",
    index=False
)

# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

assert len(weekly_table) == 52
assert len(summary) == 16

assert (
    df["lower_95"] <= df["lower_80"]
).all()

assert (
    df["lower_80"] <= df["forecast"]
).all()

assert (
    df["forecast"] <= df["upper_80"]
).all()

assert (
    df["upper_80"] <= df["upper_95"]
).all()

# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\nWEEKLY PLANNING TABLE")
print("---------------------")
print("Shape:", weekly_table.shape)
print(weekly_table.head(8).to_string(index=False))

print("\nHOSPITAL-WISE PLANNING SUMMARY")
print("------------------------------")
print(summary.to_string(index=False))

print("\nVALIDATION")
print("----------")
print("Weekly planning rows:", len(weekly_table))
print("Hospital-variable combinations:", len(summary))
print("Interval ordering: Valid")

print("\nSaved files:")
print(OUTPUT_DIR / "weekly_planning_table.csv")
print(OUTPUT_DIR / "hospital_planning_summary.csv")
