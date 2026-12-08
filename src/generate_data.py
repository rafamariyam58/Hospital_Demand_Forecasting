
import numpy as np
import pandas as pd
from pathlib import Path

# Reproducibility
rng = np.random.default_rng(42)

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Historical period
START_DATE = "2023-01-01"
END_DATE = "2025-12-31"

dates = pd.date_range(START_DATE, END_DATE, freq="D")

# Fictional hospital profiles
hospitals = {
    "Hospital A": {"type": "Large multispecialty", "scale": 1.40},
    "Hospital B": {"type": "Medium general", "scale": 1.00},
    "Hospital C": {"type": "Small community", "scale": 0.65},
    "Hospital D": {"type": "Specialised", "scale": 0.85},
}

hospital_names = list(hospitals.keys())

# Daily demand pattern
def date_probabilities(date_index):
    weekday = date_index.day_of_week
    month = date_index.month

    # Lower outpatient activity on Sundays
    weekday_factor = np.where(weekday == 6, 0.55, 1.0)

    # Gradual annual growth
    days_elapsed = np.arange(len(date_index))
    growth_factor = 1 + 0.00035 * days_elapsed

    # Monsoon-related demand increase
    monsoon_factor = np.where(
        (month >= 6) & (month <= 9), 1.18, 1.0
    )

    # Festival-period variation (illustrative)
    festival_factor = np.ones(len(date_index))
    festival_factor[
        ((month == 3) & (date_index.day <= 10)) |
        ((month == 10) & (date_index.day >= 15)) |
        ((month == 11) & (date_index.day <= 10))
    ] = 1.10

    weights = (
        weekday_factor
        * growth_factor
        * monsoon_factor
        * festival_factor
    )

    return weights / weights.sum()


date_prob = date_probabilities(dates)


def generate_dates(n):
    return pd.to_datetime(
        rng.choice(dates.to_numpy(), size=n, p=date_prob)
    )


def choose_hospitals(n):
    weights = np.array([
        hospitals[h]["scale"] for h in hospital_names
    ])
    weights = weights / weights.sum()

    return rng.choice(hospital_names, size=n, p=weights)


def add_quality_issues(df, missing_columns=None):
    df = df.copy()

    # Introduce a small number of duplicate records
    duplicate_count = int(len(df) * 0.002)
    duplicates = df.sample(
        n=duplicate_count, random_state=42
    )
    df = pd.concat([df, duplicates], ignore_index=True)

    # Introduce missing values
    if missing_columns:
        for column in missing_columns:
            missing_count = int(len(df) * 0.01)
            indexes = rng.choice(
                df.index, size=missing_count, replace=False
            )
            df.loc[indexes, column] = np.nan

    return df


# 1. OPD visits: 250,000 records
n_opd = 250_000

opd_visit_dates = generate_dates(n_opd)
opd = pd.DataFrame({
    "visit_id": [f"OPD{i:07d}" for i in range(n_opd)],
    "hospital": choose_hospitals(n_opd),
    "visit_date": opd_visit_dates,
    "patient_dob": (
    pd.Series(opd_visit_dates)
    - pd.to_timedelta(
        rng.integers(18 * 365, 80 * 365, n_opd),
        unit="D"
    )
),
    "diagnosis": rng.choice(
        ["Fever", "Dengue", "Diabetes", "Hypertension",
         "Respiratory infection", "General consultation"],
        size=n_opd
    ),
    "department": rng.choice(
        ["General Medicine", "Paediatrics", "Cardiology",
         "Orthopaedics", "Emergency"],
        size=n_opd
    )
})

# 2. Admissions: 50,000 records
n_admissions = 50_000

admission_dates = generate_dates(n_admissions)
length_of_stay = rng.integers(1, 16, n_admissions)

admissions = pd.DataFrame({
    "admission_id": [f"ADM{i:07d}" for i in range(n_admissions)],
    "hospital": choose_hospitals(n_admissions),
    "admission_date": admission_dates,
    "discharge_date": admission_dates + pd.to_timedelta(
        length_of_stay, unit="D"
    ),
    "patient_dob": admission_dates - pd.to_timedelta(
        rng.integers(18 * 365, 85 * 365, n_admissions), unit="D"
    ),
    "diagnosis": rng.choice(
        ["Dengue", "Pneumonia", "Cardiac condition",
         "Diabetes complications", "Surgery", "Other"],
        size=n_admissions
    ),
    "length_of_stay": length_of_stay
})

# 3. Laboratory tests: 150,000 records
n_lab = 150_000

lab = pd.DataFrame({
    "test_id": [f"LAB{i:07d}" for i in range(n_lab)],
    "hospital": choose_hospitals(n_lab),
    "test_date": generate_dates(n_lab),
    "test_type": rng.choice(
        ["CBC", "Blood Sugar", "Lipid Profile",
         "Liver Function", "Kidney Function",
         "Dengue Test", "Thyroid Test"],
        size=n_lab
    ),
    "test_charge": rng.choice(
        [250, 350, 500, 750, 1000, 1500],
        size=n_lab
    )
})

# 4. Billing: 50,000 records
n_billing = 50_000

billing = pd.DataFrame({
    "bill_id": [f"BILL{i:07d}" for i in range(n_billing)],
    "hospital": choose_hospitals(n_billing),
    "billing_date": generate_dates(n_billing),
    "service_type": rng.choice(
        ["Consultation", "Admission", "Laboratory",
         "Pharmacy", "Diagnostic Imaging"],
        size=n_billing
    ),
    "revenue": np.round(
        rng.lognormal(mean=7.2, sigma=0.8, size=n_billing),
        2
    )
})

# Introduce data-quality issues
opd = add_quality_issues(
    opd, ["diagnosis", "patient_dob"]
)

admissions = add_quality_issues(
    admissions, ["discharge_date"]
)

lab = add_quality_issues(
    lab, ["test_type"]
)

billing = add_quality_issues(
    billing, ["revenue"]
)


# Introduce and record a few extreme billing values
outlier_indexes = rng.choice(
    billing.index, size=25, replace=False
)

# Save the identities of the selected records
outlier_records = billing.loc[
    outlier_indexes, ["bill_id", "hospital", "billing_date"]
].copy()

outlier_records.to_csv(
    DATA_DIR / "injected_billing_outliers.csv",
    index=False
)

# Inflate the selected bills
billing.loc[outlier_indexes, "revenue"] *= 10


# Save datasets
datasets = {
    "opd_visits.csv": opd,
    "admissions.csv": admissions,
    "lab_tests.csv": lab,
    "billing.csv": billing
}

for filename, dataframe in datasets.items():
    dataframe.to_csv(DATA_DIR / filename, index=False)
    print(f"{filename}: {len(dataframe):,} records saved")

print("\nSynthetic dataset generation completed!")
print("Data folder:", DATA_DIR)
