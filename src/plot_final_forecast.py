
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"
FIGURE_DIR = BASE_DIR / "figures"
FIGURE_DIR.mkdir(exist_ok=True)

# Load historical weekly data
historical = pd.read_csv(
    OUTPUT_DIR.parent / "data" / "processed" /
    "weekly_model_data.csv"
)

# Load final forecasts
forecast = pd.read_csv(
    OUTPUT_DIR / "final_13_week_forecasts_calibrated.csv"
)

# Filter Hospital A - OPD visits
historical = historical[
    (historical["hospital"] == "Hospital A")
].copy()

forecast = forecast[
    (forecast["hospital"] == "Hospital A") &
    (forecast["variable"] == "opd_visits")
].copy()

historical["week_start"] = pd.to_datetime(historical["week_start"])
forecast["week_start"] = pd.to_datetime(forecast["week_start"])

historical = historical.sort_values("week_start")
forecast = forecast.sort_values("week_start")

# Plot
plt.figure(figsize=(14, 7))

plt.plot(
    historical["week_start"],
    historical["opd_visits"],
    label="Historical OPD Visits",
    linewidth=2
)

plt.plot(
    forecast["week_start"],
    forecast["forecast"],
    label="13-Week Forecast",
    linewidth=2
)

# Prediction intervals
plt.fill_between(
    forecast["week_start"],
    forecast["lower_95"],
    forecast["upper_95"],
    alpha=0.15,
    label="95% Prediction Interval"
)

plt.fill_between(
    forecast["week_start"],
    forecast["lower_80"],
    forecast["upper_80"],
    alpha=0.30,
    label="80% Prediction Interval"
)

plt.axvline(
    forecast["week_start"].min(),
    linestyle="--",
    linewidth=1,
    label="Forecast Start"
)

plt.title("Hospital A - 13-Week OPD Demand Forecast")
plt.xlabel("Week")
plt.ylabel("OPD Visits")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "final_forecast_hospital_A_OPD.png",
    dpi=300
)

plt.close()

print("Final forecast chart saved successfully.")
print("Forecast observations:", len(forecast))
print("Selected model:", forecast["selected_model"].iloc[0])
