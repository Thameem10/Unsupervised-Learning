import joblib
import pandas as pd
import numpy as np
from pathlib import Path

# ----------------------------
# Load Model (thresholds dict)
# ----------------------------

BASE_DIR   = Path(__file__).resolve().parent.parent
model_path = BASE_DIR / "models" / "ship_clustering_model.pkl"

model_info = joblib.load(model_path)
print("Model loaded successfully.")
print(f"  Type            : {model_info['type']}")
print(f"  Low  Threshold  : {model_info['low_threshold']:.4f}")
print(f"  High Threshold  : {model_info['high_threshold']:.4f}")

performance_cols = model_info["performance_cols"]
low_threshold    = model_info["low_threshold"]
high_threshold   = model_info["high_threshold"]
cluster_names    = model_info["cluster_names"]

# ----------------------------
# Create New Sample Input
# Only 5 performance features needed
# Replace values with real ship data
# ----------------------------

# NOTE: These values must be STANDARDIZED (scaled)
# the same way your training data was scaled
# (StandardScaler was applied in preprocessing).
# Use 0.0 for any feature to represent an average ship.
# Positive value = above average, Negative = below average.

new_sample = pd.DataFrame(
    [[
        0.85,       # Efficiency_nm_per_kWh    (scaled value)
        0.50,       # Profit_per_Voyage        (scaled value)
       -0.30,       # Operational_Cost_USD     (scaled value, negative = low cost = good)
        0.70,       # Average_Load_Percentage  (scaled value)
       -0.40,       # Turnaround_Time_hours    (scaled value, negative = fast = good)
    ]],
    columns=performance_cols
)

print("\nInput Sample:")
print(new_sample.T.rename(columns={0: "Value"}))

# ----------------------------
# Calculate Performance Score
# Same formula used in training:
#  + Efficiency_nm_per_kWh  → higher = better
#  + Profit_per_Voyage       → higher = better
#  - Operational_Cost_USD    → lower  = better
#  + Average_Load_Percentage → higher = better
#  - Turnaround_Time_hours   → lower  = better
# ----------------------------

score = (
      new_sample["Efficiency_nm_per_kWh"].values[0]
    + new_sample["Profit_per_Voyage"].values[0]
    - new_sample["Operational_Cost_USD"].values[0]
    + new_sample["Average_Load_Percentage"].values[0]
    - new_sample["Turnaround_Time_hours"].values[0]
)

print(f"\nComposite Performance Score : {score:.4f}")
print(f"  Low  threshold            : < {low_threshold:.4f}  → Low Performance")
print(f"  Mid  range                : {low_threshold:.4f} to {high_threshold:.4f}  → Average Performance")
print(f"  High threshold            : ≥ {high_threshold:.4f}  → High Performance")

# ----------------------------
# Assign Performance Tier
# (same logic as train.py)
# ----------------------------

if score >= high_threshold:
    predicted_cluster = 2
elif score >= low_threshold:
    predicted_cluster = 1
else:
    predicted_cluster = 0

tier_name = cluster_names[predicted_cluster]

# ----------------------------
# Print Result
# ----------------------------

tier_colors = {
    0: "🔴",
    1: "🟡",
    2: "🟢"
}

tier_descriptions = {
    0: (
        "High operational cost, low efficiency, slow turnaround.\n"
        "   → Action : Review fuel consumption and port operations.\n"
        "   → Focus  : Reduce Operational_Cost and Turnaround_Time."
    ),
    1: (
        "Moderate performance across all metrics.\n"
        "   → Action : Identify the weakest feature and target it.\n"
        "   → Focus  : Small improvements can push to High tier."
    ),
    2: (
        "Low cost, high efficiency, high profit — benchmark ship.\n"
        "   → Action : Use as operational standard for the fleet.\n"
        "   → Focus  : Maintain current operational practices."
    )
}

print("\n" + "="*50)
print(f"  {tier_colors[predicted_cluster]}  Predicted Cluster  : {predicted_cluster}")
print(f"  {tier_colors[predicted_cluster]}  Performance Tier   : {tier_name}")
print(f"  {tier_colors[predicted_cluster]}  Score              : {score:.4f}")
print("="*50)
print(f"\n  What this means:")
print(f"  {tier_descriptions[predicted_cluster]}")
print("="*50)