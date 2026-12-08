from pathlib import Path

import numpy as np
import pandas as pd

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from sklearn.ensemble import RandomForestRegressor


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

FORECAST_HORIZON = 13

VARIABLES = [
    "opd_visits",
    "admissions",
    "lab_tests",
    "adjusted_billing_revenue"
]

LAGS = [1, 2, 4, 8, 13, 52]


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_DIR / "weekly_model_data.csv")
df["week_start"] = pd.to_datetime(df["week_start"])

best_models = pd.read_csv(
    OUTPUT_DIR / "best_models_by_segment.csv"
)

future_dates = pd.date_range(
    start=df["week_start"].max() + pd.Timedelta(weeks=1),
    periods=FORECAST_HORIZON,
    freq="W-SUN"
)


# --------------------------------------------------
# RANDOM FOREST FORECAST FUNCTION
# --------------------------------------------------

def create_lag_features(data):

    features = pd.DataFrame(index=data.index)

    for lag in LAGS:
        features[f"lag_{lag}"] = data.shift(lag)

    return features


def forecast_random_forest(series):

    features = create_lag_features(series)

    model_data = features.copy()
    model_data["target"] = series

    model_data = model_data.dropna()

    X = model_data.drop(columns="target")
    y = model_data["target"]

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X, y)

    history = list(series.values)
    predictions = []

    for _ in range(FORECAST_HORIZON):

        row = {}

        for lag in LAGS:
            row[f"lag_{lag}"] = history[-lag]

        X_future = pd.DataFrame([row])

        prediction = max(
            0,
            model.predict(X_future)[0]
        )

        predictions.append(prediction)
        history.append(prediction)

    return predictions


# --------------------------------------------------
# FINAL FORECASTING
# --------------------------------------------------

final_results = []

for _, selection in best_models.iterrows():

    hospital = selection["hospital"]
    variable = selection["variable"]
    selected_model = selection["model"]

    series = (
        df[df["hospital"] == hospital]
        .sort_values("week_start")[variable]
        .reset_index(drop=True)
    )

    print(
        f"Forecasting {hospital} | {variable} "
        f"| {selected_model}"
    )

    forecast = None
    lower = None
    upper = None

    # ----------------------------------------------
    # ETS SEASONAL
    # ----------------------------------------------

    if selected_model == "ETS Seasonal":

        model = ExponentialSmoothing(
            series,
            trend="add",
            damped_trend=True,
            seasonal="add",
            seasonal_periods=52
        )

        fitted = model.fit(optimized=True)

        forecast = fitted.forecast(FORECAST_HORIZON)

        residuals = series - fitted.fittedvalues
        residual_sd = residuals.std()

        lower = forecast - 1.96 * residual_sd
        upper = forecast + 1.96 * residual_sd

    # ----------------------------------------------
    # ETS NON-SEASONAL
    # ----------------------------------------------

    elif selected_model == "ETS Non-Seasonal":

        model = ExponentialSmoothing(
            series,
            trend="add",
            damped_trend=True
        )

        fitted = model.fit(optimized=True)

        forecast = fitted.forecast(FORECAST_HORIZON)

        residuals = series - fitted.fittedvalues
        residual_sd = residuals.std()

        lower = forecast - 1.96 * residual_sd
        upper = forecast + 1.96 * residual_sd

    # ----------------------------------------------
    # SARIMA
    # ----------------------------------------------

    elif selected_model == "SARIMA":

        model = SARIMAX(
            series,
            order=(1, 1, 1),
            seasonal_order=(1, 1, 1, 52),
            enforce_stationarity=False,
            enforce_invertibility=False
        )

        fitted = model.fit(disp=False, maxiter=200)

        prediction = fitted.get_forecast(
            steps=FORECAST_HORIZON
        )

        forecast = prediction.predicted_mean
        interval = prediction.conf_int(alpha=0.05)

        lower = interval.iloc[:, 0]
        upper = interval.iloc[:, 1]

    # ----------------------------------------------
    # PROPHET
    # ----------------------------------------------

    elif selected_model in [
        "Prophet",
        "Prophet Non-Seasonal"
    ]:

        prophet_data = pd.DataFrame({
            "ds": pd.to_datetime(
                df[df["hospital"] == hospital]["week_start"]
            ).sort_values().values,
            "y": series.values
        })

        yearly_setting = (
            5 if selected_model == "Prophet" else False
        )

        model = Prophet(
            yearly_seasonality=yearly_setting,
            weekly_seasonality=False,
            daily_seasonality=False,
            seasonality_mode="additive",
            changepoint_prior_scale=0.05,
            interval_width=0.95,
            uncertainty_samples=300
        )

        model.fit(prophet_data)

        future = model.make_future_dataframe(
            periods=FORECAST_HORIZON,
            freq="W-SUN",
            include_history=False
        )

        prediction = model.predict(future)

        forecast = prediction["yhat"].values
        lower = prediction["yhat_lower"].values
        upper = prediction["yhat_upper"].values

    # ----------------------------------------------
    # RANDOM FOREST
    # ----------------------------------------------

    elif selected_model == "Random Forest":

        forecast = forecast_random_forest(series)

        # Residual-based approximate prediction intervals
        features = create_lag_features(series)

        model_data = features.copy()
        model_data["target"] = series
        model_data = model_data.dropna()

        X = model_data.drop(columns="target")
        y = model_data["target"]

        residual_model = RandomForestRegressor(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1
        )

        residual_model.fit(X, y)

        residuals = y - residual_model.predict(X)
        residual_sd = residuals.std()

        lower = np.array(forecast) - 1.96 * residual_sd
        upper = np.array(forecast) + 1.96 * residual_sd

    else:

        raise ValueError(
            f"Unknown model: {selected_model}"
        )

       # ----------------------------------------------
    # STORE RESULTS
    # ----------------------------------------------

    forecast_values = np.asarray(forecast).flatten()
    lower_values = np.asarray(lower).flatten()
    upper_values = np.asarray(upper).flatten()

    for i in range(FORECAST_HORIZON):

        final_results.append({
            "hospital": hospital,
            "variable": variable,
            "selected_model": selected_model,
            "week_start": future_dates[i],
            "forecast": max(0, float(forecast_values[i])),
            "lower_95": max(0, float(lower_values[i])),
            "upper_95": max(0, float(upper_values[i]))
        })

# --------------------------------------------------
# SAVE FINAL FORECASTS
# --------------------------------------------------

final_forecasts = pd.DataFrame(final_results)

final_forecasts.to_csv(
    OUTPUT_DIR / "final_13_week_forecasts.csv",
    index=False
)

print("\nFINAL FORECASTING COMPLETED")
print("---------------------------")

print("Forecast observations:", len(final_forecasts))
print("Hospital-variable combinations:",
      final_forecasts.groupby(
          ["hospital", "variable"]
      ).ngroups)

print("\nForecast date range:")
print(
    final_forecasts["week_start"].min(),
    "to",
    final_forecasts["week_start"].max()
)

print("\nSaved:")
print(OUTPUT_DIR / "final_13_week_forecasts.csv")