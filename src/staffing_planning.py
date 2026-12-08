
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"

# Load estimated bed occupancy
df = pd.read_csv(
    OUTPUT_DIR / "bed_capacity_planning.csv"
)

# Illustrative staffing assumptions
nurse_ratio = 5
doctor_ratio = 15

# Calculate staffing requirements
df["nurses_required"] = np.ceil(
    df["estimated_occupied_beds"] / nurse_ratio
).astype(int)

df["doctors_required"] = np.ceil(
    df["estimated_occupied_beds"] / doctor_ratio
).astype(int)

# Total indicative direct-care staff
df["total_staff_required"] = (
    df["nurses_required"] + df["doctors_required"]
)

# Save weekly staffing plan
df.to_csv(
    OUTPUT_DIR / "staffing_planning.csv",
    index=False
)

# Hospital-wise average requirements
summary = (
    df.groupby("hospital")
    .agg(
        average_occupied_beds=("estimated_occupied_beds", "mean"),
        average_nurses=("nurses_required", "mean"),
        average_doctors=("doctors_required", "mean"),
        average_total_staff=("total_staff_required", "mean"),
        peak_occupied_beds=("estimated_occupied_beds", "max"),
        peak_nurses=("nurses_required", "max"),
        peak_doctors=("doctors_required", "max")
    )
    .round(2)
    .reset_index()
)

summary.to_csv(
    OUTPUT_DIR / "staffing_summary.csv",
    index=False
)

print("STAFFING CAPACITY PLANNING")
print("--------------------------")
print("Nurse ratio: 1 per", nurse_ratio, "occupied beds")
print("Doctor ratio: 1 per", doctor_ratio, "occupied beds")

print("\nAverage and peak staffing by hospital:")
print(summary.to_string(index=False))

print("\nSaved:")
print("outputs/staffing_planning.csv")
print("outputs/staffing_summary.csv")
