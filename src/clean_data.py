
import pandas as pd
from pathlib import Path

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Dataset configuration
datasets = {
    "opd_visits": {
        "date_columns": ["visit_date", "patient_dob"],
        "id_column": "visit_id"
    },
    "admissions": {
        "date_columns": [
            "admission_date", "discharge_date", "patient_dob"
        ],
        "id_column": "admission_id"
    },
    "lab_tests": {
        "date_columns": ["test_date"],
        "id_column": "test_id"
    },
    "billing": {
        "date_columns": ["billing_date"],
        "id_column": "bill_id"
    }
}

# Clean each dataset
for name, config in datasets.items():

    print("\n" + "=" * 50)
    print(f"Cleaning: {name}")
    print("=" * 50)

    # Load raw data
    df = pd.read_csv(RAW_DIR / f"{name}.csv")

    original_rows = len(df)

    # Remove duplicate records using unique ID
    df = df.drop_duplicates(
        subset=config["id_column"],
        keep="first"
    )

    duplicates_removed = original_rows - len(df)

    # Convert date columns
    for column in config["date_columns"]:
        df[column] = pd.to_datetime(
            df[column], errors="coerce"
        )

    # Sort by main date column
    main_date = config["date_columns"][0]
    df = df.sort_values(main_date)

    # Save cleaned data
    output_path = PROCESSED_DIR / f"{name}_cleaned.csv"
    df.to_csv(output_path, index=False)

    print(f"Original records: {original_rows:,}")
    print(f"Duplicates removed: {duplicates_removed:,}")
    print(f"Cleaned records: {len(df):,}")
    print(f"Missing values remaining: {df.isna().sum().sum():,}")
    print(f"Saved to: {output_path}")

print("\nAll datasets cleaned successfully!")
