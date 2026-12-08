
from pathlib import Path
import pandas as pd
import numpy as np
import warnings

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tools.sm_exceptions import ConvergenceWarning

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load data
df = pd.read_csv(DATA_DIR / "weekly_model_data.csv")
df["week_start"] = pd.to_datetime(df["week_start"])

target_columns = [
    "opd_visits",
    "admissions",
    "lab_tests",
    "adjusted_billing_revenue"
]

INITIAL_TRAIN_WEEKS = 104
FORECAST_HORIZON = 13
STEP_SIZE = 13
SEASONAL_PERIODS = 52

results = []
diagnostics = []

for hospital in sorted(df["hospital"].unique()):

    hospital_df = (
        df[df["hospital"] == hospital]
        .sort_values("week_start")
        .reset_index(drop=True)
    )

    for target in target_columns:

        values = hospital_df[target].to_numpy(dtype=float)

        fold_number = 1
        train_end = INITIAL_TRAIN_WEEKS

        while train_end + FORECAST_HORIZON <= len(values):

            train = values[:train_end]
            actual = values[
                train_end:train_end + FORECAST_HORIZON
            ]

            try:
                model = ExponentialSmoothing(
                    train,
                    trend="add",
                    damped_trend=True,
                    seasonal="add",
                    seasonal_periods=SEASONAL_PERIODS,
                    initialization_method="estimated"
                )

                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")

                    fitted_model = model.fit(optimized=True)

                convergence_warnings = [
                    str(w.message)
                    for w in caught
                    if issubclass(w.category, ConvergenceWarning)
                ]

                converged = (
                    len(convergence_warnings) == 0
                    and fitted_model.mle_retvals.get("success", True)
                )

                forecast = fitted_model.forecast(
                    FORECAST_HORIZON
                )

                forecast = np.maximum(forecast, 0)

                error = actual - forecast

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
                        "error": error[i]
                    })

                diagnostics.append({
                    "hospital": hospital,
                    "variable": target,
                    "fold": fold_number,
                    "converged": bool(converged),
                    "warning_count": len(convergence_warnings),
                    "warning_details": "; ".join(
                        convergence_warnings
                    ),
                    "aic": getattr(fitted_model, "aic", np.nan),
                    "sse": getattr(fitted_model, "sse", np.nan)
                })

            except Exception as e:
                diagnostics.append({
                    "hospital": hospital,
                    "variable": target,
                    "fold": fold_number,
                    "converged": False,
                    "warning_count": 0,
                    "warning_details": str(e),
                    "aic": np.nan,
                    "sse": np.nan
                })

            fold_number += 1
            train_end += STEP_SIZE

# Save forecasts
forecast_df = pd.DataFrame(results)
forecast_path = OUTPUT_DIR / "ets_forecasts.csv"
forecast_df.to_csv(forecast_path, index=False)

# Calculate performance metrics
metrics = []

for (hospital, variable), group in forecast_df.groupby(
    ["hospital", "variable"]
):

    nonzero = group["actual"] != 0

    mape = (
        np.mean(
            np.abs(
                group.loc[nonzero, "error"] /
                group.loc[nonzero, "actual"]
            )
        ) * 100
        if nonzero.any()
        else np.nan
    )

    bias = (group["forecast"] - group["actual"]).mean()

    metrics.append({
        "hospital": hospital,
        "variable": variable,
        "MAPE": mape,
        "Bias": bias
    })

metrics_df = pd.DataFrame(metrics)
metrics_path = OUTPUT_DIR / "ets_metrics.csv"
metrics_df.to_csv(metrics_path, index=False)

# Save convergence diagnostics
diagnostics_df = pd.DataFrame(diagnostics)

diagnostics_path = OUTPUT_DIR / "ets_diagnostics.csv"
diagnostics_df.to_csv(diagnostics_path, index=False)

# Display results
print("ETS MODEL DIAGNOSTICS")
print("---------------------")

print("Forecast observations:", len(forecast_df))
print("Total model fits:", len(diagnostics_df))

print("\nConvergence summary:")
print(
    diagnostics_df["converged"]
    .value_counts(dropna=False)
    .rename(index={True: "Converged", False: "Not converged"})
)

print("\nDetails of unsuccessful fits:")
print(
    diagnostics_df.loc[
        ~diagnostics_df["converged"],
        ["hospital", "variable", "fold", "warning_count",
         "warning_details"]
    ].to_string(index=False)
)

print("\nETS performance metrics:")
print(metrics_df.to_string(index=False))

print("\nSaved files:")
print(forecast_path)
print(metrics_path)
print(diagnostics_path)
