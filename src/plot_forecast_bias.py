
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
INPUT_FILE = BASE_DIR / "outputs" / "all_model_comparison.csv"
FIGURE_DIR = BASE_DIR / "figures"
FIGURE_DIR.mkdir(exist_ok=True)

# Load comparison data
df = pd.read_csv(INPUT_FILE)
df.columns = df.columns.str.strip().str.lower()

# Calculate average bias for each model
bias_summary = (
    df.groupby("model")["bias"]
    .mean()
    .sort_values()
)

# Plot
plt.figure(figsize=(12, 6))

bars = plt.bar(
    bias_summary.index,
    bias_summary.values
)

plt.axhline(0, linewidth=1)
plt.title("Average Forecast Bias Across Models")
plt.xlabel("Forecasting Model")
plt.ylabel("Average Forecast Bias")
plt.xticks(rotation=30, ha="right")
plt.grid(axis="y", alpha=0.25)

# Add values to bars
for bar in bars:
    value = bar.get_height()
    offset = 3 if value >= 0 else -12

    plt.annotate(
        f"{value:,.2f}",
        (bar.get_x() + bar.get_width() / 2, value),
        xytext=(0, offset),
        textcoords="offset points",
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "forecast_bias_comparison.png",
    dpi=300
)

plt.close()

print("Forecast bias chart saved successfully.")
print(bias_summary)
