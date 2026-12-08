
from pathlib import Path
import pandas as pd
import numpy as np

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load data
df = pd.read_csv(DATA_DIR / "weekly_model_data.csv")
df["week_start"] = pd.to_datetime(df["week_start"])

# Variables to forecast
target_columns = [
    "opd_visits",
    "admissions",
    "lab_tests",
    "adjusted_billing_revenue"
]

# Backtesting settings
INITIAL_TRAIN_WEEKS = 104
FORECAST_HORIZON = 13
STEP_SIZE = 13
SEASONAL_LAG = 52

results = []

# Run separately for each hospital and variable
for hospital in sorted(df["hospital"].unique()):

    hospital_df = (
        df[df["hospital"] == hospital]
        .sort_values("week_start")
        .reset_index(drop=True)
    )

    for target in target_columns:

        values = hospital_df[target].to_numpy()

        fold_number = 1
        train_end = INITIAL_TRAIN_WEEKS

        while train_end + FORECAST_HORIZON <= len(values):

            # Actual values for the next 13 weeks
            actual = values[
                train_end:train_end + FORECAST_HORIZON
            ]

            # Forecast using values from 52 weeks earlier
            forecast = values[
                train_end - SEASONAL_LAG:
                train_end - SEASONAL_LAG + FORECAST_HORIZON
            ]

            # Calculate errors
            errors = actual - forecast

            # MAPE (avoid division by zero)
            nonzero_mask = actual != 0

            if nonzero_mask.any():
                mape = np.mean(
                    np.abs(errors[nonzero_mask] / actual[nonzero_mask])
                ) * 100
            else:
                mape = np.nan

            # Mean forecast bias
            bias = np.mean(forecast - actual)

            # Store results
            for i in range(FORECAST_HORIZON):
                results.append({
                    "hospital": hospital,
                    "variable": target,
                    "fold": fold_number,
                    "week_start": hospital_df.loc[
                        train_end + i, "week_start"
                    ],
                    "actual": actual[i],
                    "forecast": forecast[i],
                    "error": errors[i]
                })

            fold_number += 1
            train_end += STEP_SIZE

# Save individual forecasts
forecast_df = pd.DataFrame(results)

forecast_path = OUTPUT_DIR / "seasonal_naive_forecasts.csv"
forecast_df.to_csv(forecast_path, index=False)

# Calculate overall metrics for each hospital and variable
metrics = (
    forecast_df.groupby(["hospital", "variable"])
    .apply(
        lambda group: pd.Series({
            "MAPE": (
                np.mean(
                    np.abs(
                        group.loc[group["actual"] != 0, "error"] /
                        group.loc[group["actual"] != 0, "actual"]
                    )
                ) * 100
                if (group["actual"] != 0).any()
                else np.nan
            ),
            "Bias": (group["forecast"] - group["actual"]).mean()
        }),
        include_groups=False
    )
    .reset_index()
)

metrics_path = OUTPUT_DIR / "seasonal_naive_metrics.csv"
metrics.to_csv(metrics_path, index=False)

print("SEASONAL NAIVE BASELINE RESULTS")
print("--------------------------------")
print("Forecast observations:", len(forecast_df))
print("Hospital-variable combinations:", len(metrics))

print("\nPerformance metrics:")
print(metrics.to_string(index=False))

print("\nSaved forecasts to:", forecast_path)
print("Saved metrics to:", metrics_path)
