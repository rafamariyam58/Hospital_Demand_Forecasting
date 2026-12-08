
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"

# Load final hospital-level forecasts
df = pd.read_csv(
    OUTPUT_DIR / "final_13_week_forecasts_calibrated.csv"
)

# Keep admissions forecasts
admissions = df[
    df["variable"] == "admissions"
].copy()

# Average length of stay from synthetic data
average_los = 8.0

# Estimate occupied beds
admissions["estimated_occupied_beds"] = (
    admissions["forecast"] * average_los / 7
)

admissions["estimated_beds_lower_95"] = (
    admissions["lower_95"] * average_los / 7
)

admissions["estimated_beds_upper_95"] = (
    admissions["upper_95"] * average_los / 7
)

# Round results
columns = [
    "forecast",
    "estimated_occupied_beds",
    "estimated_beds_lower_95",
    "estimated_beds_upper_95"
]

admissions[columns] = admissions[columns].round(2)

# Save planning table
bed_plan = admissions[
    [
        "week_start",
        "hospital",
        "forecast",
        "estimated_occupied_beds",
        "estimated_beds_lower_95",
        "estimated_beds_upper_95"
    ]
]

bed_plan.to_csv(
    OUTPUT_DIR / "bed_capacity_planning.csv",
    index=False
)

print("BED CAPACITY PLANNING")
print("---------------------")
print("Average length of stay:", average_los, "days")
print("Planning records:", len(bed_plan))

print("\nAverage estimated occupied beds by hospital:")

print(
    bed_plan.groupby("hospital")[
        "estimated_occupied_beds"
    ].mean().round(2)
)

print("\nFirst 10 records:")
print(bed_plan.head(10).to_string(index=False))

print("\nSaved to outputs/bed_capacity_planning.csv")
