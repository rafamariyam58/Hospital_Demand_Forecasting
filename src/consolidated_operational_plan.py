
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"

# Load the three planning datasets
beds = pd.read_csv(
    OUTPUT_DIR / "bed_capacity_planning.csv"
)

staff = pd.read_csv(
    OUTPUT_DIR / "staffing_planning.csv"
)

followups = pd.read_csv(
    OUTPUT_DIR / "followup_call_planning.csv"
)

# Select relevant columns from each dataset
beds = beds[
    [
        "week_start",
        "hospital",
        "forecast",
        "estimated_occupied_beds",
        "estimated_beds_lower_95",
        "estimated_beds_upper_95"
    ]
].rename(columns={
    "forecast": "forecast_admissions"
})

staff = staff[
    [
        "week_start",
        "hospital",
        "nurses_required",
        "doctors_required",
        "total_staff_required"
    ]
]

followups = followups[
    [
        "week_start",
        "hospital",
        "estimated_followup_calls"
    ]
]

# Combine all three datasets
plan = beds.merge(
    staff,
    on=["week_start", "hospital"],
    how="inner",
    validate="one_to_one"
)

plan = plan.merge(
    followups,
    on=["week_start", "hospital"],
    how="inner",
    validate="one_to_one"
)

# Sort and round numerical values
plan = plan.sort_values(
    ["week_start", "hospital"]
).reset_index(drop=True)

numeric_columns = plan.select_dtypes(
    include="number"
).columns

plan[numeric_columns] = plan[numeric_columns].round(2)

# Validate the consolidated table
assert len(plan) == 52
assert plan[["week_start", "hospital"]].duplicated().sum() == 0
assert plan.isna().sum().sum() == 0

# Save consolidated operational plan
plan.to_csv(
    OUTPUT_DIR / "consolidated_operational_plan.csv",
    index=False
)

print("CONSOLIDATED OPERATIONAL PLAN")
print("-----------------------------")
print("Total records:", len(plan))
print("Hospitals:", plan["hospital"].nunique())
print("Forecast weeks:", plan["week_start"].nunique())

print("\nHospital-wise average planning requirements:")

summary = (
    plan.groupby("hospital")
    .agg(
        average_occupied_beds=("estimated_occupied_beds", "mean"),
        average_nurses=("nurses_required", "mean"),
        average_doctors=("doctors_required", "mean"),
        average_staff=("total_staff_required", "mean"),
        total_followup_calls=("estimated_followup_calls", "sum")
    )
    .round(2)
)

print(summary.to_string())

print("\nFirst 10 records:")
print(plan.head(10).to_string(index=False))

print("\nValidation successful.")
print("Saved to outputs/consolidated_operational_plan.csv")
