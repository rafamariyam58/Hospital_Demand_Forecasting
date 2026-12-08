
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"

# Load final hospital-level forecasts
df = pd.read_csv(
    OUTPUT_DIR / "final_13_week_forecasts_calibrated.csv"
)

# Select admissions forecasts
admissions = df[
    df["variable"] == "admissions"
].copy()

# Illustrative assumptions
followup_rate = 1.00
calls_per_patient = 1

# Estimate follow-up calls
admissions["estimated_followup_calls"] = (
    admissions["forecast"]
    * followup_rate
    * calls_per_patient
).round(0).astype(int)

# Save weekly hospital-level estimates
followup_plan = admissions[
    [
        "week_start",
        "hospital",
        "forecast",
        "estimated_followup_calls"
    ]
].copy()

followup_plan.to_csv(
    OUTPUT_DIR / "followup_call_planning.csv",
    index=False
)

# Hospital-wise summary
summary = (
    followup_plan.groupby("hospital")
    .agg(
        average_weekly_admissions=("forecast", "mean"),
        average_weekly_calls=("estimated_followup_calls", "mean"),
        total_forecast_calls=("estimated_followup_calls", "sum")
    )
    .round(2)
    .reset_index()
)

summary.to_csv(
    OUTPUT_DIR / "followup_call_summary.csv",
    index=False
)

print("FOLLOW-UP CALL PLANNING")
print("-----------------------")
print("Assumed follow-up eligibility:", followup_rate * 100, "%")
print("Calls per eligible patient:", calls_per_patient)

print("\nHospital-wise summary:")
print(summary.to_string(index=False))

print("\nTotal estimated follow-up calls:",
      followup_plan["estimated_followup_calls"].sum())

print("\nSaved:")
print("outputs/followup_call_planning.csv")
print("outputs/followup_call_summary.csv")
