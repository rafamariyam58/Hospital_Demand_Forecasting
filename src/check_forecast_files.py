
import pandas as pd
from pathlib import Path

files = [
    "seasonal_naive_forecasts",
    "prophet_forecasts",
    "random_forest_forecasts"
]

for filename in files:
    path = Path("outputs") / f"{filename}.csv"
    df = pd.read_csv(path)

    print(f"\n{filename}")
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print(df.head(2))
