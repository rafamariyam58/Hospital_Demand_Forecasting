
from pathlib import Path

import pandas as pd
from prophet import Prophet


# Project directories
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Load weekly modelling dataset
df = pd.read_csv(DATA_DIR / "weekly_model_data.csv")
df["week_start"] = pd.to_datetime(df["week_start"])


# Backtesting settings
INITIAL_TRAIN = 104
FORECAST_HORIZON = 13
STEP = 13

VARIABLES = [
    "opd_visits",
    "admissions",
    "lab_tests",
    "adjusted_billing_revenue"
]

hospitals = sorted(df["hospital"].unique())

forecast_results = []
diagnostics = []


# Prophet model with yearly seasonality
for hospital in hospitals:

    for variable in VARIABLES:

        series = (
            df[df["hospital"] == hospital]
            [["week_start", variable]]
            .sort_values("week_start")
            .reset_index(drop=True)
        )

        for fold in range(4):

            train_end = INITIAL_TRAIN + fold * STEP
            test_end = train_end + FORECAST_HORIZON

            train = series.iloc[:train_end].copy()
            test = series.iloc[train_end:test_end].copy()

            prophet_train = train.rename(
                columns={
                    "week_start": "ds",
                    variable: "y"
                }
            )

            model = Prophet(
                yearly_seasonality=False,
                weekly_seasonality=False,
                daily_seasonality=False,
                seasonality_mode="additive",
                changepoint_prior_scale=0.05,
                interval_width=0.95,
                uncertainty_samples=300
            )

            try:
                model.fit(prophet_train)

                future = model.make_future_dataframe(
                    periods=FORECAST_HORIZON,
                    freq="W-SUN",
                    include_history=False
                )

                prediction = model.predict(future)

                for i in range(len(test)):

                    forecast_results.append({
                        "hospital": hospital,
                        "variable": variable,
                        "fold": fold + 1,
                        "week_start": test.iloc[i]["week_start"],
                        "actual": test.iloc[i][variable],
                        "forecast": max(
                            0, prediction.iloc[i]["yhat"]
                        ),
                        "lower_95": max(
                            0, prediction.iloc[i]["yhat_lower"]
                        ),
                        "upper_95": max(
                            0, prediction.iloc[i]["yhat_upper"]
                        )
                    })

                diagnostics.append({
                    "hospital": hospital,
                    "variable": variable,
                    "fold": fold + 1,
                    "status": "Success"
                })

            except Exception as e:

                diagnostics.append({
                    "hospital": hospital,
                    "variable": variable,
                    "fold": fold + 1,
                    "status": f"Failed: {str(e)}"
                })


# Save forecasts and diagnostics
forecasts = pd.DataFrame(forecast_results)
diagnostics_df = pd.DataFrame(diagnostics)

forecasts.to_csv(
    OUTPUT_DIR / "prophet_no_seasonality_forecasts.csv",
    index=False
)

diagnostics_df.to_csv(
    OUTPUT_DIR / "prophet_no_seasonality_diagnostics.csv",
    index=False
)


# Calculate performance metrics
forecasts["absolute_percentage_error"] = (
    (forecasts["actual"] - forecasts["forecast"]).abs()
    / forecasts["actual"].replace(0, pd.NA)
) * 100

forecasts["error"] = (
    forecasts["forecast"] - forecasts["actual"]
)

metrics = (
    forecasts.groupby(["hospital", "variable"])
    .agg(
        MAPE=("absolute_percentage_error", "mean"),
        Bias=("error", "mean")
    )
    .reset_index()
)

metrics.to_csv(
    OUTPUT_DIR / "prophet_no_seasonality_metrics.csv",
    index=False
)


# Display results
print("\nPROPHET MODEL RESULTS")
print("---------------------")

print("Forecast observations:", len(forecasts))
print("Total model fits:", len(diagnostics_df))

print("\nModel status:")
print(diagnostics_df["status"].value_counts())

print("\nPerformance metrics:")
print(metrics.to_string(index=False))

print("\nSaved files:")
print(OUTPUT_DIR / "prophet_no_seasonality_forecasts.csv")
print(OUTPUT_DIR / "prophet_no_seasonality_metrics.csv")
print(OUTPUT_DIR / "prophet_no_seasonality_diagnostics.csv")