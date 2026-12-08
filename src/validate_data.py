
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"

files = {
    "opd_visits": ("opd_visits_cleaned.csv", "visit_date", "visit_id"),
    "admissions": ("admissions_cleaned.csv", "admission_date", "admission_id"),
    "lab_tests": ("lab_tests_cleaned.csv", "test_date", "test_id"),
    "billing": ("billing_cleaned.csv", "billing_date", "bill_id")
}

for name, (filename, date_col, id_col) in files.items():

    df = pd.read_csv(
        DATA_DIR / filename,
        parse_dates=[date_col]
    )

    print("\n", "=" * 45)
    print("VALIDATING:", name)
    print("=" * 45)

    print("Rows:", len(df))
    print("Duplicate IDs:", df[id_col].duplicated().sum())
    print("Date type:", df[date_col].dtype)
    print("Start date:", df[date_col].min())
    print("End date:", df[date_col].max())
    print("Missing values:", df.isna().sum().sum())

print("\nValidation completed!")
