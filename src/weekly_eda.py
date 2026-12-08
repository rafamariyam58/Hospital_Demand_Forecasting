
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "weekly_hospital_demand.csv"
FIGURES_DIR = BASE_DIR / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# Load weekly data
df = pd.read_csv(DATA_PATH)
df["week_start"] = pd.to_datetime(df["week_start"])

# Demand measures
metrics = {
    "opd_visits": "Weekly OPD Visits",
    "admissions": "Weekly Admissions",
    "lab_tests": "Weekly Lab Tests",
    "billing_revenue": "Weekly Billing Revenue (₹)"
}

sns.set_theme(style="whitegrid")

# 1. Plot weekly trends for each measure
for column, title in metrics.items():

    plt.figure(figsize=(14, 6))

    sns.lineplot(
        data=df,
        x="week_start",
        y=column,
        hue="hospital"
    )

    plt.title(title)
    plt.xlabel("Week")
    plt.ylabel(title)
    plt.legend(title="Hospital")
    plt.tight_layout()

    filename = f"{column}_weekly_trend.png"
    plt.savefig(FIGURES_DIR / filename, dpi=300)
    plt.show()
    plt.close()

# 2. Compare average weekly demand across hospitals
for column, title in metrics.items():

    plt.figure(figsize=(9, 5))

    sns.barplot(
        data=df,
        x="hospital",
        y=column,
        estimator="mean",
        errorbar=None
    )

    plt.title(f"Average {title} by Hospital")
    plt.xlabel("Hospital")
    plt.ylabel(title)
    plt.tight_layout()

    filename = f"{column}_hospital_comparison.png"
    plt.savefig(FIGURES_DIR / filename, dpi=300)
    plt.show()
    plt.close()

# 3. Display correlation between demand measures
correlation = df[list(metrics.keys())].corr()

plt.figure(figsize=(8, 6))
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Between Weekly Demand Measures")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "weekly_demand_correlation.png", dpi=300)
plt.show()
plt.close()

# 4. Summary statistics by hospital
print("\nWEEKLY DEMAND SUMMARY BY HOSPITAL")
print("=" * 55)

for hospital, group in df.groupby("hospital"):
    print(f"\n{hospital}")
    print(group[list(metrics.keys())].describe().round(2))

print("\nWeekly EDA completed!")
print("Charts saved in:", FIGURES_DIR)
