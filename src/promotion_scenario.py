
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"

# Load network-level forecasts
df = pd.read_csv(
    OUTPUT_DIR / "network_level_forecasts.csv"
)

# Select OPD forecasts
opd = df[df["variable"] == "opd_visits"].copy()

# Define hypothetical promotion assumption
promotion_uplift = 0.05

# Calculate scenario forecasts
opd["baseline_forecast"] = opd["forecast"]

opd["scenario_forecast"] = (
    opd["baseline_forecast"] * (1 + promotion_uplift)
)

opd["additional_opd_visits"] = (
    opd["scenario_forecast"] - opd["baseline_forecast"]
)

# Apply the same uplift to planning ranges
opd["scenario_lower_80"] = (
    opd["lower_80"] * (1 + promotion_uplift)
)

opd["scenario_upper_80"] = (
    opd["upper_80"] * (1 + promotion_uplift)
)

opd["scenario_lower_95"] = (
    opd["lower_95"] * (1 + promotion_uplift)
)

opd["scenario_upper_95"] = (
    opd["upper_95"] * (1 + promotion_uplift)
)

# Keep relevant columns
scenario = opd[
    [
        "week_start",
        "baseline_forecast",
        "scenario_forecast",
        "additional_opd_visits",
        "scenario_lower_80",
        "scenario_upper_80",
        "scenario_lower_95",
        "scenario_upper_95"
    ]
].copy()

# Round forecast values
numeric_columns = scenario.select_dtypes(
    include="number"
).columns

scenario[numeric_columns] = scenario[numeric_columns].round(2)

# Save scenario results
scenario.to_csv(
    OUTPUT_DIR / "promotion_scenario_forecast.csv",
    index=False
)

print("PROMOTIONAL SCENARIO ANALYSIS")
print("-----------------------------")
print("Assumed OPD demand uplift: 5%")
print("Forecast weeks:", len(scenario))

print("\nScenario results:")
print(scenario.head(10).to_string(index=False))

print("\nTotal baseline OPD forecast:",
      round(scenario["baseline_forecast"].sum(), 2))

print("Total scenario OPD forecast:",
      round(scenario["scenario_forecast"].sum(), 2))

print("Additional projected OPD visits:",
      round(scenario["additional_opd_visits"].sum(), 2))

print("\nSaved to outputs/promotion_scenario_forecast.csv")
