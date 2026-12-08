
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"

# Selected models for each hospital-variable combination
best_models = pd.read_csv(
    OUTPUT_DIR / "best_models_by_segment.csv"
)

# Final point forecasts
final_forecasts = pd.read_csv(
    OUTPUT_DIR / "final_13_week_forecasts.csv"
)

# Backtesting files corresponding to each selected model
model_files = {
    "Prophet": "prophet_forecasts.csv",
    "Prophet Non-Seasonal": "prophet_no_seasonality_forecasts.csv",
    "ETS Seasonal": "ets_forecasts.csv",
    "ETS Non-Seasonal": "ets_no_seasonality_forecasts.csv",
    "Random Forest": "random_forest_forecasts.csv"
}

calibrated_results = []
diagnostics = []

for _, selection in best_models.iterrows():

    hospital = selection["hospital"]
    variable = selection["variable"]
    model_name = selection["model"]

    filename = model_files[model_name]

    backtest = pd.read_csv(OUTPUT_DIR / filename)

    # Select matching hospital-variable observations
    segment = backtest[
        (backtest["hospital"] == hospital) &
        (backtest["variable"] == variable)
    ].copy()

    # Error = actual - forecast
    segment["error"] = (
        segment["actual"] - segment["forecast"]
    )

    errors = segment["error"].dropna()

    if len(errors) < 20:
        raise ValueError(
            f"Insufficient calibration errors for "
            f"{hospital} - {variable}"
        )

    # Calculate empirical error quantiles
    lower_error_80 = errors.quantile(0.10)
    upper_error_80 = errors.quantile(0.90)

    lower_error_95 = errors.quantile(0.025)
    upper_error_95 = errors.quantile(0.975)

    # Select final forecasts for this segment
    final_segment = final_forecasts[
        (final_forecasts["hospital"] == hospital) &
        (final_forecasts["variable"] == variable)
    ].copy()

    # 80% empirical forecast interval
    final_segment["lower_80"] = (
        final_segment["forecast"] + lower_error_80
    ).clip(lower=0)

    final_segment["upper_80"] = (
        final_segment["forecast"] + upper_error_80
    ).clip(lower=0)

    # 95% empirical forecast interval
    final_segment["lower_95"] = (
        final_segment["forecast"] + lower_error_95
    ).clip(lower=0)

    final_segment["upper_95"] = (
        final_segment["forecast"] + upper_error_95
    ).clip(lower=0)

    calibrated_results.append(final_segment)

    # Historical calibration diagnostics
    diagnostics.append({
        "hospital": hospital,
        "variable": variable,
        "selected_model": model_name,
        "calibration_observations": len(errors),

        "lower_error_80": lower_error_80,
        "upper_error_80": upper_error_80,

        "historical_coverage_80_pct": (
            (
                (errors >= lower_error_80) &
                (errors <= upper_error_80)
            ).mean() * 100
        ),

        "lower_error_95": lower_error_95,
        "upper_error_95": upper_error_95,

        "historical_coverage_95_pct": (
            (
                (errors >= lower_error_95) &
                (errors <= upper_error_95)
            ).mean() * 100
        )
    })

# Combine all calibrated forecasts
calibrated_forecasts = pd.concat(
    calibrated_results,
    ignore_index=True
)

diagnostics_df = pd.DataFrame(diagnostics)

# Save final forecasts with both intervals
calibrated_forecasts.to_csv(
    OUTPUT_DIR / "final_13_week_forecasts_calibrated.csv",
    index=False
)

# Save interval calibration diagnostics
diagnostics_df.to_csv(
    OUTPUT_DIR / "interval_calibration_diagnostics.csv",
    index=False
)

print("\n80% AND 95% INTERVAL CALIBRATION COMPLETED")
print("-------------------------------------------")

print(
    "Forecast observations:",
    len(calibrated_forecasts)
)

print(
    "Hospital-variable combinations:",
    calibrated_forecasts.groupby(
        ["hospital", "variable"]
    ).ngroups
)

print("\nCALIBRATION DIAGNOSTICS")
print(diagnostics_df.round(3).to_string(index=False))

print("\nSaved files:")
print(
    OUTPUT_DIR /
    "final_13_week_forecasts_calibrated.csv"
)

print(
    OUTPUT_DIR /
    "interval_calibration_diagnostics.csv"
)
