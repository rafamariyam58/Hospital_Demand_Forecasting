
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT_DIR / "data" / "processed" / "weekly_model_data.csv"
FOLDS_FILE = ROOT_DIR / "outputs" / "backtesting_folds.csv"

OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

FORECAST_FILE = OUTPUT_DIR / "random_forest_forecasts.csv"
METRICS_FILE = OUTPUT_DIR / "random_forest_metrics.csv"


VARIABLES = [
    "opd_visits",
    "admissions",
    "lab_tests",
    "adjusted_billing_revenue"
]

LAGS = [1, 2, 4, 8, 13, 52]


# --------------------------------------------------
# 2. CREATE LAG FEATURES
# --------------------------------------------------

def create_features(series):

    data = pd.DataFrame({"y": series})

    for lag in LAGS:
        data[f"lag_{lag}"] = data["y"].shift(lag)

    return data.dropna()


# --------------------------------------------------
# 3. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_FILE, parse_dates=["week_start"])
folds = pd.read_csv(FOLDS_FILE)

all_forecasts = []


# --------------------------------------------------
# 4. ROLLING-ORIGIN BACKTESTING
# --------------------------------------------------

for hospital in sorted(df["hospital"].unique()):

    for variable in VARIABLES:

        hospital_data = (
            df[df["hospital"] == hospital]
            .sort_values("week_start")
            .set_index("week_start")[variable]
        )

        for _, fold in folds.iterrows():

            train_end = pd.to_datetime(fold["train_end"])
            test_start = pd.to_datetime(fold["test_start"])
            test_end = pd.to_datetime(fold["test_end"])

            train = hospital_data.loc[:train_end]
            test = hospital_data.loc[test_start:test_end]

            if len(test) != 13:
                continue

            features = create_features(train)

            X_train = features.drop(columns="y")
            y_train = features["y"]

            model = RandomForestRegressor(
                n_estimators=300,
                max_depth=8,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1
            )

            model.fit(X_train, y_train)

            history = train.tolist()
            predictions = []

            for _ in range(13):

                row = {
                    f"lag_{lag}": history[-lag]
                    for lag in LAGS
                }

                X_future = pd.DataFrame([row])

                prediction = model.predict(X_future)[0]
                prediction = max(0, prediction)

                predictions.append(prediction)
                history.append(prediction)

            fold_forecasts = pd.DataFrame({
                "week_start": test.index,
                "hospital": hospital,
                "variable": variable,
                "fold": fold["fold"],
                "actual": test.values,
                "forecast": predictions
            })

            all_forecasts.append(fold_forecasts)


# --------------------------------------------------
# 5. SAVE FORECASTS
# --------------------------------------------------

forecast_df = pd.concat(all_forecasts, ignore_index=True)

forecast_df.to_csv(FORECAST_FILE, index=False)


# --------------------------------------------------
# 6. CALCULATE PERFORMANCE METRICS
# --------------------------------------------------

metrics = []

for (hospital, variable), group in forecast_df.groupby(
    ["hospital", "variable"]
):

    mape = mean_absolute_percentage_error(
        group["actual"],
        group["forecast"]
    ) * 100

    bias = (group["forecast"] - group["actual"]).mean()

    metrics.append({
        "hospital": hospital,
        "variable": variable,
        "MAPE": mape,
        "Bias": bias
    })

metrics_df = pd.DataFrame(metrics)

metrics_df.to_csv(METRICS_FILE, index=False)


# --------------------------------------------------
# 7. DISPLAY RESULTS
# --------------------------------------------------

print("\nRANDOM FOREST MODEL RESULTS")
print("---------------------------")

print("Forecast observations:", len(forecast_df))
print("Hospital-variable combinations:", len(metrics_df))

print("\nPerformance metrics:")
print(metrics_df.to_string(index=False))

print("\nSaved files:")
print(FORECAST_FILE)
print(METRICS_FILE)
