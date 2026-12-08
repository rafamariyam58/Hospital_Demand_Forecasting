
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

file_path = (
    BASE_DIR / "outputs" /
    "final_13_week_forecasts_calibrated.csv"
)

df = pd.read_csv(file_path)

print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

print("\nHospital A - OPD visits:")
print(
    df[
        (df["hospital"] == "Hospital A") &
        (df["variable"] == "opd_visits")
    ].head()
)
