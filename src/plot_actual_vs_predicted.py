
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"
FIGURE_DIR = BASE_DIR / "figures"
FIGURE_DIR.mkdir(exist_ok=True)

# Load forecasts
seasonal = pd.read_csv(OUTPUT_DIR / "seasonal_naive_forecasts.csv")
prophet = pd.read_csv(OUTPUT_DIR / "prophet_forecasts.csv")
random_forest = pd.read_csv(OUTPUT_DIR / "random_forest_forecasts.csv")

# Filter Hospital A - OPD visits
def filter_data(df):
    df = df[
        (df["hospital"] == "Hospital A") &
        (df["variable"] == "opd_visits")
    ].copy()

    df["week_start"] = pd.to_datetime(df["week_start"])
    return df.sort_values(["fold", "week_start"])

seasonal = filter_data(seasonal)
prophet = filter_data(prophet)
random_forest = filter_data(random_forest)

# Use actual values from the seasonal naive file
actual = seasonal[["fold", "week_start", "actual"]].copy()

# Combine forecasts
comparison = actual.merge(
    seasonal[["fold", "week_start", "forecast"]].rename(
        columns={"forecast": "Seasonal Naive"}
    ),
    on=["fold", "week_start"]
)

comparison = comparison.merge(
    prophet[["fold", "week_start", "forecast"]].rename(
        columns={"forecast": "Prophet"}
    ),
    on=["fold", "week_start"]
)

comparison = comparison.merge(
    random_forest[["fold", "week_start", "forecast"]].rename(
        columns={"forecast": "Random Forest"}
    ),
    on=["fold", "week_start"]
)

# Plot
plt.figure(figsize=(14, 6))

plt.plot(comparison["week_start"], comparison["actual"],
         label="Actual", linewidth=2)

plt.plot(comparison["week_start"], comparison["Seasonal Naive"],
         label="Seasonal Naive", alpha=0.8)

plt.plot(comparison["week_start"], comparison["Prophet"],
         label="Prophet", alpha=0.8)

plt.plot(comparison["week_start"], comparison["Random Forest"],
         label="Random Forest", alpha=0.8)

plt.title("Actual vs Predicted OPD Visits - Hospital A")
plt.xlabel("Week")
plt.ylabel("OPD Visits")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "actual_vs_predicted_hospital_A_OPD.png",
    dpi=300
)

plt.close()

print("Chart saved successfully.")
print("Number of observations:", len(comparison))
