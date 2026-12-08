
from pathlib import Path
import pandas as pd

# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT_DIR / "outputs"

# Model result files
model_files = {
    "Seasonal Naive": "seasonal_naive_metrics.csv",
    "ETS Seasonal": "ets_metrics.csv",
    "ETS Non-Seasonal": "ets_no_seasonality_metrics.csv",
    "SARIMA": "sarima_metrics.csv",
    "Prophet": "prophet_metrics.csv",
    "Prophet Non-Seasonal": "prophet_no_seasonality_metrics.csv",
    "Random Forest": "random_forest_metrics.csv"
}

all_results = []

# Load and combine results
for model_name, filename in model_files.items():

    file_path = OUTPUT_DIR / filename

    if not file_path.exists():
        print(f"Missing file: {filename}")
        continue

    df = pd.read_csv(file_path)
    df["model"] = model_name

    all_results.append(df)

# Combine all models
comparison = pd.concat(all_results, ignore_index=True)

# Save detailed comparison
comparison.to_csv(
    OUTPUT_DIR / "all_model_comparison.csv",
    index=False
)

# Rank models by MAPE for each hospital and variable
comparison["MAPE_rank"] = (
    comparison.groupby(["hospital", "variable"])["MAPE"]
    .rank(method="min")
)

# Identify best model for each combination
best_models = (
    comparison.sort_values("MAPE")
    .groupby(["hospital", "variable"])
    .first()
    .reset_index()
)

best_models.to_csv(
    OUTPUT_DIR / "best_models_by_segment.csv",
    index=False
)

print("\nMODEL COMPARISON")
print("----------------")

print("\nTotal model results:", len(comparison))
print("Hospital-variable combinations:",
      comparison.groupby(["hospital", "variable"]).ngroups)

print("\nBEST MODEL FOR EACH SEGMENT")
print(best_models[
    ["hospital", "variable", "model", "MAPE", "Bias"]
].to_string(index=False))

print("\nSaved:")
print(OUTPUT_DIR / "all_model_comparison.csv")
print(OUTPUT_DIR / "best_models_by_segment.csv")
