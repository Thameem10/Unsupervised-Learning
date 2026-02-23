import joblib
import pandas as pd
import numpy as np
from pathlib import Path

# ----------------------------
# Load Model
# ----------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
model_path = BASE_DIR / "models" / "ship_clustering_model.pkl"

model = joblib.load(model_path)
print("Model loaded successfully.")

# ----------------------------
# Create New Sample Input
# Replace values with real data
# ----------------------------

# Encoding Reference (LabelEncoder order — alphabetical):
# Ship_Type           : 0=Bulk Carrier, 1=Container Ship, 2=Fish Carrier, 3=Tanker, ...
# Route_Type          : 0=Coastal, 1=International, 2=Local, ...
# Engine_Type         : 0=Diesel, 1=Gas Turbine, 2=Steam Turbine, ...
# Maintenance_Status  : 0=Good, 1=Needs Repair, 2=Under Maintenance, ...
# Weather_Condition   : 0=Clear, 1=Cloudy, 2=Foggy, 3=Rainy, 4=Stormy, ...

new_sample = pd.DataFrame(
    [[
        1,          # Ship_Type                       
        1,          # Route_Type                       
        0,          # Engine_Type                      
        0,          # Maintenance_Status               
        17.5,       # Speed_Over_Ground_knots
        5000.0,     # Engine_Power_kW
        320.0,      # Distance_Traveled_nm
        6.5,        # Draft_meters
        0,          # Weather_Condition                
        15000.0,    # Cargo_Weight_tons
        85000.0,    # Operational_Cost_USD
        120000.0,   # Revenue_per_Voyage_USD
        24.0,       # Turnaround_Time_hours
        0.85,       # Efficiency_nm_per_kWh
        0.6,        # Seasonal_Impact_Score
        5,          # Weekly_Voyage_Count
        80.0,       # Average_Load_Percentage
        6,          # Month                            (1–12)
        2,          # DayOfWeek                        (0=Monday … 6=Sunday)
        2,          # Quarter                          (1–4)
        23,         # WeekOfYear                       (1–52)
        17.5 / (80.0 + 1e-5),   # Speed_Load_Ratio   (auto-calculated)
        5 * 80.0                 # Voyage_Intensity    (auto-calculated)
    ]],
    columns=[
        "Ship_Type",
        "Route_Type",
        "Engine_Type",
        "Maintenance_Status",
        "Speed_Over_Ground_knots",
        "Engine_Power_kW",
        "Distance_Traveled_nm",
        "Draft_meters",
        "Weather_Condition",
        "Cargo_Weight_tons",
        "Operational_Cost_USD",
        "Revenue_per_Voyage_USD",
        "Turnaround_Time_hours",
        "Efficiency_nm_per_kWh",
        "Seasonal_Impact_Score",
        "Weekly_Voyage_Count",
        "Average_Load_Percentage",
        "Month",
        "DayOfWeek",
        "Quarter",
        "WeekOfYear",
        "Speed_Load_Ratio",
        "Voyage_Intensity"
    ]
)

print("\nInput Sample:")
print(new_sample.T.rename(columns={0: "Value"}))

# ----------------------------
# Predict Cluster
# ----------------------------

predicted_cluster = model.predict(new_sample)

print("\n" + "="*40)
print(f"  Predicted Cluster : {predicted_cluster[0]}")
print("="*40)

# ----------------------------
# Cluster Interpretation
# (Update labels after analyzing
#  your cluster summary output)
# ----------------------------

cluster_labels = {
    0: "Low Efficiency / High Cost Ships",
    1: "High Performance Ships",
    2: "Moderate Load / Coastal Ships",
    3: "Heavy Cargo / Slow Ships",
    4: "Lightweight / Fast Ships",
}

label = cluster_labels.get(predicted_cluster[0], "Unknown Cluster")
print(f"  Cluster Meaning   : {label}")
print("="*40)
print("\nNote: Update cluster_labels dict based on your")
print("      cluster summary from training output.")