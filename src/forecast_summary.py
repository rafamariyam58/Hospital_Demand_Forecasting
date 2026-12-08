from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    BASE_DIR / "outputs" / "final_13_week_forecasts.csv"
)

summary = (
    df.groupby(["hospital", "variable"])
    .agg(
        selected_model=("selected_model", "first"),
        average_forecast=("forecast", "mean"),
        minimum_forecast=("forecast", "min"),
        maximum_forecast=("forecast", "max"),
        average_lower=("lower_95", "mean"),
        average_upper=("upper_95", "mean")
    )
    .reset_index()
)

print(summary.round(2).to_string(index=False))

summary.to_csv(
    BASE_DIR / "outputs" / "forecast_summary.csv",
    index=False
)

print("\nSummary saved successfully.")