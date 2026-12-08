from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"

files = [
    "prophet_forecasts.csv",
    "prophet_no_seasonality_forecasts.csv",
    "ets_forecasts.csv",
    "ets_no_seasonality_forecasts.csv",
    "random_forest_forecasts.csv"
]

for filename in files:

    path = OUTPUT_DIR / filename

    print("\n" + "=" * 60)
    print(filename)
    print("=" * 60)

    df = pd.read_csv(path)

    print("Columns:", df.columns.tolist())
    print(df.head(3).to_string(index=False))