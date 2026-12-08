# Hospital Demand Forecasting

**Weekly Hospital Demand Forecasting Using Time-Series and Machine Learning Models**

An end-to-end forecasting project that uses time-series and machine learning techniques to predict hospital demand and support operational planning.

## 1. Project Overview

This project develops a weekly demand forecasting framework for a simulated network of four community hospitals in Pune, India.

It forecasts four key operational measures:
- Outpatient Department (OPD) visits
- Hospital admissions
- Laboratory tests
- Billing revenue

The project evaluates multiple forecasting approaches, compares their predictive performance through rolling-origin backtesting, and generates 13-week forecasts with operational planning outputs.

**Important:** All hospital names, records and observations are synthetic. The project does not use real patient or hospital data.

## 2. Project Objectives

- Develop an end-to-end hospital demand forecasting workflow.
- Compare time-series and machine learning forecasting models.
- Evaluate forecasting accuracy using rolling-origin backtesting.
- Generate hospital-level and network-level demand forecasts.
- Translate forecasts into illustrative capacity and operational planning insights.

## 3. Dataset Description

The project uses synthetic daily data covering **1 January 2023 to 31 December 2025**.

| Dataset | Generated records |
|---|---:|
| OPD visits | 250,000 |
| Admissions | 50,000 |
| Laboratory tests | 150,000 |
| Billing | 50,000 |
| **Total** | **500,000** |

The data represent four fictional hospitals with different activity levels.

After cleaning and weekly aggregation, the modelling dataset contains:
- 624 observations
- 156 complete weeks per hospital
- 4 hospitals
- 4 operational measures
- 16 hospital-measure time series

## 4. Forecasting Methodology

Seven forecasting configurations were evaluated:

1. Seasonal Naive
2. ETS Seasonal
3. ETS Non-Seasonal
4. SARIMA
5. Prophet
6. Prophet Non-Seasonal
7. Random Forest

### Model Evaluation

An expanding-window rolling-origin backtesting approach was used.

- Initial training window: 104 weeks
- Number of folds: 4
- Forecast horizon per fold: 13 weeks
- Total test observations per series: 52 weeks

**Evaluation metrics:** Mean Absolute Percentage Error (MAPE) and forecast bias.

The best-performing model was selected separately for each hospital-measure series.

## 5. Key Results

### Average Model Performance

| Forecasting model | Average MAPE |
|---|---:|
| Prophet | 8.44% |
| Random Forest | 9.80% |
| ETS Seasonal | 9.81% |
| ETS Non-Seasonal | 10.51% |
| Prophet Non-Seasonal | 11.02% |
| SARIMA | 11.11% |
| Seasonal Naive | 13.04% |

### Best Model Selection

- Prophet was selected for 12 of the 16 hospital-measure series.
- ETS Seasonal was selected for 2 series.
- Random Forest was selected for 1 series.
- Prophet Non-Seasonal was selected for 1 series.

The average MAPE across the 16 selected segment-level models was **8.28%**.

Each selected model achieved a lower MAPE than its corresponding Seasonal Naive benchmark.

*Note: These are comparative backtesting results. The same folds were used for model selection and performance reporting, so the results are not an independent final holdout estimate.*

## 6. Operational Planning and Additional Analysis

The project extends beyond forecasting through:

- 13-week hospital-level demand forecasts.
- Empirical error-based 80% and 95% planning ranges.
- Network-level forecast aggregation and reconciliation.
- Bed capacity estimation using average length of stay.
- Illustrative nursing and doctor staffing estimates.
- Follow-up call workload planning.
- A hypothetical 5% OPD promotion sensitivity scenario.

These planning outputs use simplified assumptions and should not be interpreted as actual hospital staffing recommendations or causal estimates.

## 7. Tools and Technologies

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Statsmodels
- Scikit-learn
- Prophet
- Excel
- GitHub

## 8. Repository Structure

```text
Hospital_Demand_Forecasting/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── Hospital_Demand_Forecasting.ipynb
│
├── src/
│
├── outputs/
│
├── figures/
│
├── reports/
│
└── README.md
```

## 9. Project Limitations

- The dataset is entirely synthetic and represents fictional hospitals.
- Simulated patterns do not establish real-world healthcare demand relationships.
- Forecast ranges are empirical planning ranges, not guaranteed prediction intervals.
- Staffing and bed estimates rely on simplified assumptions.
- The promotion scenario is illustrative and does not establish a causal marketing effect.
- Independent holdout validation would provide stronger evidence of forecasting performance.

## 10. Conclusion

This project demonstrates an end-to-end approach to hospital demand forecasting, combining data preparation, exploratory analysis, time-series modelling, machine learning, model evaluation and operational planning.

The findings illustrate how different forecasting models can be applied across multiple demand measures and how their outputs can be translated into planning-oriented insights.

**Project type:** Data Analytics | Time-Series Forecasting | Machine Learning | Operational Planning

**Data:** Synthetic case study — fictional hospitals in Pune, India.# Hospital Demand Forecasting

**Weekly Hospital Demand Forecasting Using Time-Series and Machine Learning Models**

An end-to-end forecasting project that uses time-series and machine learning techniques to predict hospital demand and support operational planning.

## 1. Project Overview

This project develops a weekly demand forecasting framework for a simulated network of four community hospitals in Pune, India.

It forecasts four key operational measures:
- Outpatient Department (OPD) visits
- Hospital admissions
- Laboratory tests
- Billing revenue

The project evaluates multiple forecasting approaches, compares their predictive performance through rolling-origin backtesting, and generates 13-week forecasts with operational planning outputs.

**Important:** All hospital names, records and observations are synthetic. The project does not use real patient or hospital data.

## 2. Project Objectives

- Develop an end-to-end hospital demand forecasting workflow.
- Compare time-series and machine learning forecasting models.
- Evaluate forecasting accuracy using rolling-origin backtesting.
- Generate hospital-level and network-level demand forecasts.
- Translate forecasts into illustrative capacity and operational planning insights.

## 3. Dataset Description

The project uses synthetic daily data covering **1 January 2023 to 31 December 2025**.

| Dataset | Generated records |
|---|---:|
| OPD visits | 250,000 |
| Admissions | 50,000 |
| Laboratory tests | 150,000 |
| Billing | 50,000 |
| **Total** | **500,000** |

The data represent four fictional hospitals with different activity levels.

After cleaning and weekly aggregation, the modelling dataset contains:
- 624 observations
- 156 complete weeks per hospital
- 4 hospitals
- 4 operational measures
- 16 hospital-measure time series

## 4. Forecasting Methodology

Seven forecasting configurations were evaluated:

1. Seasonal Naive
2. ETS Seasonal
3. ETS Non-Seasonal
4. SARIMA
5. Prophet
6. Prophet Non-Seasonal
7. Random Forest

### Model Evaluation

An expanding-window rolling-origin backtesting approach was used.

- Initial training window: 104 weeks
- Number of folds: 4
- Forecast horizon per fold: 13 weeks
- Total test observations per series: 52 weeks

**Evaluation metrics:** Mean Absolute Percentage Error (MAPE) and forecast bias.

The best-performing model was selected separately for each hospital-measure series.

## 5. Key Results

### Average Model Performance

| Forecasting model | Average MAPE |
|---|---:|
| Prophet | 8.44% |
| Random Forest | 9.80% |
| ETS Seasonal | 9.81% |
| ETS Non-Seasonal | 10.51% |
| Prophet Non-Seasonal | 11.02% |
| SARIMA | 11.11% |
| Seasonal Naive | 13.04% |

### Best Model Selection

- Prophet was selected for 12 of the 16 hospital-measure series.
- ETS Seasonal was selected for 2 series.
- Random Forest was selected for 1 series.
- Prophet Non-Seasonal was selected for 1 series.

The average MAPE across the 16 selected segment-level models was **8.28%**.

Each selected model achieved a lower MAPE than its corresponding Seasonal Naive benchmark.

*Note: These are comparative backtesting results. The same folds were used for model selection and performance reporting, so the results are not an independent final holdout estimate.*

## 6. Operational Planning and Additional Analysis

The project extends beyond forecasting through:

- 13-week hospital-level demand forecasts.
- Empirical error-based 80% and 95% planning ranges.
- Network-level forecast aggregation and reconciliation.
- Bed capacity estimation using average length of stay.
- Illustrative nursing and doctor staffing estimates.
- Follow-up call workload planning.
- A hypothetical 5% OPD promotion sensitivity scenario.

These planning outputs use simplified assumptions and should not be interpreted as actual hospital staffing recommendations or causal estimates.

## 7. Tools and Technologies

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Statsmodels
- Scikit-learn
- Prophet
- Excel
- GitHub

## 8. Repository Structure

```text
Hospital_Demand_Forecasting/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── Hospital_Demand_Forecasting.ipynb
│
├── src/
│
├── outputs/
│
├── figures/
│
├── reports/
│
└── README.md
```

## 9. Project Limitations

- The dataset is entirely synthetic and represents fictional hospitals.
- Simulated patterns do not establish real-world healthcare demand relationships.
- Forecast ranges are empirical planning ranges, not guaranteed prediction intervals.
- Staffing and bed estimates rely on simplified assumptions.
- The promotion scenario is illustrative and does not establish a causal marketing effect.
- Independent holdout validation would provide stronger evidence of forecasting performance.

## 10. Conclusion

This project demonstrates an end-to-end approach to hospital demand forecasting, combining data preparation, exploratory analysis, time-series modelling, machine learning, model evaluation and operational planning.

The findings illustrate how different forecasting models can be applied across multiple demand measures and how their outputs can be translated into planning-oriented insights.

**Project type:** Data Analytics | Time-Series Forecasting | Machine Learning | Operational Planning

**Data:** Synthetic case study — fictional hospitals in Pune, India.
