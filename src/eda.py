
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
FIGURE_DIR = PROJECT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Load datasets
opd = pd.read_csv(
    DATA_DIR / "opd_visits_cleaned.csv",
    parse_dates=["visit_date"]
)

admissions = pd.read_csv(
    DATA_DIR / "admissions_cleaned.csv",
    parse_dates=["admission_date"]
)

lab = pd.read_csv(
    DATA_DIR / "lab_tests_cleaned.csv",
    parse_dates=["test_date"]
)

billing = pd.read_csv(
    DATA_DIR / "billing_cleaned.csv",
    parse_dates=["billing_date"]
)

# Map datasets to their date columns
datasets = {
    "OPD Visits": (opd, "visit_date"),
    "Admissions": (admissions, "admission_date"),
    "Lab Tests": (lab, "test_date"),
    "Billing Revenue": (billing, "billing_date")
}

# 1. Hospital-wise activity
print("\n1. HOSPITAL-WISE ACTIVITY")

for name, (df, date_col) in datasets.items():
    print(f"\n{name}")
    print(df["hospital"].value_counts().sort_index())

# 2. Monthly trends
print("\n2. MONTHLY TRENDS")

for name, (df, date_col) in datasets.items():

    monthly = (
        df.dropna(subset=[date_col])
        .assign(month=lambda x: x[date_col].dt.to_period("M"))
        .groupby("month")
        .size()
    )

    print(f"\n{name}")
    print(monthly.head())

# 3. Monthly demand plots
for name, (df, date_col) in datasets.items():

    monthly = (
        df.dropna(subset=[date_col])
        .assign(month=lambda x: x[date_col].dt.to_period("M"))
        .groupby(["month", "hospital"])
        .size()
        .unstack(fill_value=0)
    )

    ax = monthly.plot(figsize=(12, 5), marker="o")

    ax.set_title(f"Monthly {name} by Hospital")
    ax.set_xlabel("Month")
    ax.set_ylabel("Number of records")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    filename = name.lower().replace(" ", "_") + "_monthly.png"
    plt.savefig(FIGURE_DIR / filename, dpi=150)
    plt.close()

# 4. Weekday patterns
print("\n4. WEEKDAY PATTERNS")

for name, (df, date_col) in datasets.items():

    weekday = (
        df.dropna(subset=[date_col])
        .assign(weekday=lambda x: x[date_col].dt.day_name())
        .groupby("weekday")
        .size()
        .reindex([
            "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday"
        ])
    )

    print(f"\n{name}")
    print(weekday)

# 5. Billing revenue analysis
print("\n5. BILLING REVENUE")

print("\nRevenue summary:")
print(billing["revenue"].describe())

print("\nRevenue by hospital:")
print(billing.groupby("hospital")["revenue"].agg(
    ["count", "mean", "median", "sum"]
))

print("\nEDA completed!")
print("Charts saved in:", FIGURE_DIR)
