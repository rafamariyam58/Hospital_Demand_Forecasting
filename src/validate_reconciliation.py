
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BASE_DIR / "outputs"

hospital = pd.read_csv(
    OUTPUT_DIR / "final_13_week_forecasts_calibrated.csv"
)

network = pd.read_csv(
    OUTPUT_DIR / "network_level_forecasts.csv"
)

measures = [
    "opd_visits",
    "admissions",
    "lab_tests",
    "adjusted_billing_revenue"
]

for measure in measures:
    expected = (
        hospital[hospital["variable"] == measure]
        .groupby("week_start")["forecast"]
        .sum()
        .sort_index()
    )

    actual = (
        network[network["variable"] == measure]
        .set_index("week_start")["forecast"]
        .sort_index()
    )

    assert expected.equals(actual), (
        f"Reconciliation failed for {measure}"
    )

print("All four measures successfully reconciled.")
print("Hospital-level forecasts equal network-level totals.")
print("Validation complete.")
