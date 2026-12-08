
import pandas as pd
from pathlib import Path

# Locate raw data
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "raw"

files = [
    "opd_visits.csv",
    "admissions.csv",
    "lab_tests.csv",
    "billing.csv"
]

for filename in files:

    print("\n" + "=" * 60)
    print(f"DATASET: {filename}")
    print("=" * 60)

    df = pd.read_csv(DATA_DIR / filename)

    # 1. Dimensions
    print("\n1. Dataset dimensions:")
    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]}")

    # 2. Column names and data types
    print("\n2. Data types:")
    print(df.dtypes)

    # 3. Missing values
    print("\n3. Missing values:")
    print(df.isnull().sum())

    # 4. Duplicate records
    print("\n4. Duplicate records:")
    print(df.duplicated().sum())

    # 5. Summary statistics
    print("\n5. Summary statistics:")
    print(df.describe(include="all").to_string())

    # 6. Hospital distribution
    print("\n6. Records by hospital:")
    print(df["hospital"].value_counts())

print("\nData inspection completed!")
