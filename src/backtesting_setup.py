
from pathlib import Path
import pandas as pd

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load model-ready dataset
df = pd.read_csv(DATA_DIR / "weekly_model_data.csv")
df["week_start"] = pd.to_datetime(df["week_start"])

# Backtesting settings
INITIAL_TRAIN_WEEKS = 104
FORECAST_HORIZON = 13
STEP_SIZE = 13

# Get the common weekly dates
weeks = sorted(df["week_start"].unique())
total_weeks = len(weeks)

# Generate rolling-origin folds
folds = []

fold_number = 1
train_end = INITIAL_TRAIN_WEEKS

while train_end + FORECAST_HORIZON <= total_weeks:

    train_weeks = weeks[:train_end]
    test_weeks = weeks[train_end:train_end + FORECAST_HORIZON]

    folds.append({
        "fold": fold_number,
        "train_start": train_weeks[0],
        "train_end": train_weeks[-1],
        "test_start": test_weeks[0],
        "test_end": test_weeks[-1],
        "training_weeks": len(train_weeks),
        "forecast_weeks": len(test_weeks)
    })

    fold_number += 1
    train_end += STEP_SIZE

# Convert to DataFrame
folds_df = pd.DataFrame(folds)

# Save fold details
output_path = OUTPUT_DIR / "backtesting_folds.csv"
folds_df.to_csv(output_path, index=False)

# Display results
print("ROLLING-ORIGIN BACKTESTING SETUP")
print("--------------------------------")

print("\nTotal historical weeks:", total_weeks)
print("Initial training period:", INITIAL_TRAIN_WEEKS)
print("Forecast horizon:", FORECAST_HORIZON)
print("Step size:", STEP_SIZE)

print("\nBacktesting folds:")
print(folds_df.to_string(index=False))

print("\nTotal folds:", len(folds_df))
print("\nSaved to:", output_path)
