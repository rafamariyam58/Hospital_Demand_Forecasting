
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
INPUT_FILE = BASE_DIR / "outputs" / "all_model_comparison.csv"
FIGURE_DIR = BASE_DIR / "figures"
FIGURE_DIR.mkdir(exist_ok=True)

# Load model comparison results
df = pd.read_csv(INPUT_FILE)

print("Available columns:")
print(df.columns.tolist())

# Standardise column names
df.columns = df.columns.str.strip().str.lower()

# Model comparison by MAPE

plt.figure(figsize=(12, 6))

ax = sns.barplot(
    data=df,
    x="model",
    y="mape",
    errorbar=None
)

# Add MAPE values above each bar
for container in ax.containers:
    ax.bar_label(container, fmt="%.2f%%", padding=3)

plt.title("Forecast Accuracy Comparison Across Models")
plt.xlabel("Forecasting Model")
plt.ylabel("Average MAPE (%)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "model_comparison_mape.png",
    dpi=300
)
plt.close()

print("Updated model comparison chart saved.")
