
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"

# Load hospital-level forecasts
df = pd.read_csv(
    OUTPUT_DIR / "final_13_week_forecasts_calibrated.csv"
)

measures = [
    "opd_visits",
    "admissions",
    "lab_tests",
    "adjusted_billing_revenue"
]

# Aggregate forecasts separately for each measure
network_tables = []

for measure in measures:
    columns = [
        "forecast",
        "lower_80",
        "upper_80",
        "lower_95",
        "upper_95"
    ]

    temp = (
        df.pivot_table(
            index="week_start",
            columns="variable",
            values=columns
        )
    )

    # Select this measure's forecast columns
    result = pd.DataFrame({
        "week_start": temp.index,
        "variable": measure,
        "forecast": temp["forecast"][measure].values,
        "lower_80": temp["lower_80"][measure].values,
        "upper_80": temp["upper_80"][measure].values,
        "lower_95": temp["lower_95"][measure].values,
        "upper_95": temp["upper_95"][measure].values
    })

    # Sum across the four hospitals
    # (the pivot above retains hospital-level values,
    # so aggregate directly from the original data)
    weekly = (
        df[df["variable"] == measure]
        .groupby("week_start")[columns]
        .sum()
        .reset_index()
    )

    weekly["variable"] = measure
    network_tables.append(weekly)

network_forecast = pd.concat(
    network_tables,
    ignore_index=True
)

network_forecast.to_csv(
    OUTPUT_DIR / "network_level_forecasts.csv",
    index=False
)

print("Network-level forecast created.")
print("Shape:", network_forecast.shape)
print(network_forecast.head(10).to_string(index=False))
print("\nSaved to outputs/network_level_forecasts.csv")
