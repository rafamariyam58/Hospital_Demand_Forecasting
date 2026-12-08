
from pathlib import Path
import pandas as pd

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

# Load cleaned datasets
opd = pd.read_csv(RAW_DIR / "opd_visits_cleaned.csv")
admissions = pd.read_csv(RAW_DIR / "admissions_cleaned.csv")
lab = pd.read_csv(RAW_DIR / "lab_tests_cleaned.csv")
billing_original = pd.read_csv(RAW_DIR / "billing_flagged.csv")
billing_adjusted = pd.read_csv(RAW_DIR / "billing_adjusted.csv")

# Convert dates to datetime
opd["visit_date"] = pd.to_datetime(opd["visit_date"])
admissions["admission_date"] = pd.to_datetime(admissions["admission_date"])
lab["test_date"] = pd.to_datetime(lab["test_date"])
billing_original["billing_date"] = pd.to_datetime(
    billing_original["billing_date"]
)

billing_adjusted["billing_date"] = pd.to_datetime(
    billing_adjusted["billing_date"]
)

# Assign each transaction to its week's Sunday start date
def add_week_start(df, date_column):
    df = df.copy()
    days_since_sunday = (df[date_column].dt.day_of_week + 1) % 7
    df["week_start"] = (
        df[date_column] - pd.to_timedelta(days_since_sunday, unit="D")
    )
    return df

opd = add_week_start(opd, "visit_date")
admissions = add_week_start(admissions, "admission_date")
lab = add_week_start(lab, "test_date")
billing_original = add_week_start(
    billing_original, "billing_date"
)

billing_adjusted = add_week_start(
    billing_adjusted, "billing_date"
)

# Aggregate weekly activity
opd_weekly = (
    opd.groupby(["week_start", "hospital"])
    .size()
    .reset_index(name="opd_visits")
)

admissions_weekly = (
    admissions.groupby(["week_start", "hospital"])
    .size()
    .reset_index(name="admissions")
)

lab_weekly = (
    lab.groupby(["week_start", "hospital"])
    .size()
    .reset_index(name="lab_tests")
)

# Aggregate billing revenue and retain the number of bills
# Aggregate original billing revenue
billing_original_weekly = (
    billing_original.groupby(["week_start", "hospital"])
    .agg(
        original_billing_revenue=(
            "revenue",
            lambda x: x.sum(min_count=1)
        ),
        billing_records=("revenue", "size"),
        injected_outlier_count=("injected_outlier", "sum")
    )
    .reset_index()
)

# Aggregate adjusted billing revenue
billing_adjusted_weekly = (
    billing_adjusted.groupby(["week_start", "hospital"])
    .agg(
        adjusted_billing_revenue=(
            "revenue",
            lambda x: x.sum(min_count=1)
        )
    )
    .reset_index()
)

# Create a complete weekly calendar for all four hospitals
hospitals = ["Hospital A", "Hospital B", "Hospital C", "Hospital D"]

weeks = pd.date_range(
    start="2023-01-01",
    end="2025-12-28",
    freq="W-SUN"
)

full_index = pd.MultiIndex.from_product(
    [weeks, hospitals],
    names=["week_start", "hospital"]
)

weekly_data = full_index.to_frame(index=False)

# Merge all weekly measures
for dataset in [
    opd_weekly,
    admissions_weekly,
    lab_weekly,
    billing_original_weekly,
    billing_adjusted_weekly
]:
    
    weekly_data = weekly_data.merge(
        dataset,
        on=["week_start", "hospital"],
        how="left"
    )

# Fill missing activity counts with zero
count_columns = ["opd_visits", "admissions", "lab_tests"]
weekly_data[count_columns] = weekly_data[count_columns].fillna(0)

# Set revenue to zero only when no billing records occurred
weekly_data.loc[
    weekly_data["billing_records"].isna(),
    ["original_billing_revenue", "adjusted_billing_revenue"]
] = 0

# Fill missing outlier counts with zero
weekly_data["injected_outlier_count"] = (
    weekly_data["injected_outlier_count"].fillna(0).astype(int)
)

# Remove internal billing-record count
weekly_data = weekly_data.drop(columns=["billing_records"])

# Sort and save
weekly_data = weekly_data.sort_values(
    ["week_start", "hospital"]
).reset_index(drop=True)

weekly_data["week_start"] = weekly_data["week_start"].dt.strftime("%Y-%m-%d")

output_path = OUTPUT_DIR / "weekly_hospital_demand.csv"
weekly_data.to_csv(output_path, index=False)

# Display results
print("Weekly aggregation completed!")
print("Dataset shape:", weekly_data.shape)
print("\nFirst five rows:")
print(weekly_data.head())
print("\nMissing values:")
print(weekly_data.isnull().sum())
print("\nWeekly date range:")
print(weekly_data["week_start"].min(), "to", weekly_data["week_start"].max())
print("\nSaved to:", output_path)
