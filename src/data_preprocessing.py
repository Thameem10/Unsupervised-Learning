from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ---------------------------------------
# Paths
# ---------------------------------------

BASE_DIR = Path().resolve().parent
DATA_PATH = BASE_DIR / "data" / "raw" / "Ship_Performance_Dataset.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------
# Load Data
# ---------------------------------------

df = pd.read_csv(DATA_PATH)

if "Id" in df.columns:
    df = df.drop(columns=["Id"])

print("Initial Shape:", df.shape)

# ---------------------------------------
# Step 1: Drop Noise Columns
# ---------------------------------------

drop_cols = ["Date", "Month", "DayOfWeek", "Quarter", "WeekOfYear"]
df = df.drop(columns=[col for col in drop_cols if col in df.columns])
print("Shape after dropping noise cols:", df.shape)

# ---------------------------------------
# Step 2: Handle Missing Values FIRST
# (before encoding)
# ---------------------------------------

# Fill categorical NaN with mode
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])
    # Clean "None" string values
    df[col] = df[col].replace("None", df[col].mode()[0])

# Fill numeric NaN with median
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

print("✔ Missing values handled.")

# Add this BEFORE Step 3 (Ordinal Encoding)
print("\nWeather_Condition unique values:", df["Weather_Condition"].unique())
print("Maintenance_Status unique values:", df["Maintenance_Status"].unique())

# ---------------------------------------
# Step 3: Ordinal Encoding
# (columns WITH a natural order)
# ---------------------------------------

# Maintenance_Status: Good < Fair < Critical 
maintenance_order = {
    "Good": 0,
    "Fair": 1 ,
    "Critical": 2
}

# Weather_Condition: Calm < Moderate < Rough 
weather_order = {
    "Calm": 0,
    "Moderate": 1,
    "Rough": 2,
}

if "Maintenance_Status" in df.columns:
    df["Maintenance_Status"] = df["Maintenance_Status"].map(maintenance_order)
    print("✔ Ordinal Encoded: Maintenance_Status")

if "Weather_Condition" in df.columns:
    df["Weather_Condition"] = df["Weather_Condition"].map(weather_order)
    print("✔ Ordinal Encoded: Weather_Condition")

# ---------------------------------------
# Step 4: One-Hot Encoding
# (columns WITHOUT a natural order)
# ---------------------------------------

ohe_cols = ["Ship_Type", "Route_Type", "Engine_Type"]
ohe_cols = [col for col in ohe_cols if col in df.columns]

df = pd.get_dummies(df, columns=ohe_cols, drop_first=False)
print(f"✔ One-Hot Encoded: {ohe_cols}")
print(f"  Shape after OHE: {df.shape}")

# ---------------------------------------
# Step 5: Remove Duplicates
# ---------------------------------------

before = len(df)
df = df.drop_duplicates()
print(f"\n✔ Duplicates removed: {before - len(df)} rows dropped.")

# ---------------------------------------
# Step 6: Outlier Capping (IQR)
# ---------------------------------------

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
print(f"\nCapping outliers in {len(num_cols)} numeric columns...")
for col in num_cols:
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    df[col] = df[col].clip(Q1 - 1.5 * IQR, Q3 + 1.5 * IQR)
print("✔ Outlier capping done.")

# ---------------------------------------
# Step 7: Feature Engineering
# ---------------------------------------

if "Speed_Over_Ground_knots" in df.columns and "Average_Load_Percentage" in df.columns:
    df["Speed_Load_Ratio"] = df["Speed_Over_Ground_knots"] / (df["Average_Load_Percentage"] + 1e-5)
    print("\n✔ Feature engineered: Speed_Load_Ratio")

if "Weekly_Voyage_Count" in df.columns and "Average_Load_Percentage" in df.columns:
    df["Voyage_Intensity"] = df["Weekly_Voyage_Count"] * df["Average_Load_Percentage"]
    print("✔ Feature engineered: Voyage_Intensity")

# Profit per Voyage — strong performance signal
if "Revenue_per_Voyage_USD" in df.columns and "Operational_Cost_USD" in df.columns:
    df["Profit_per_Voyage"] = df["Revenue_per_Voyage_USD"] - df["Operational_Cost_USD"]
    print("✔ Feature engineered: Profit_per_Voyage")

# Cost Efficiency — cost per nautical mile
if "Operational_Cost_USD" in df.columns and "Distance_Traveled_nm" in df.columns:
    df["Cost_per_nm"] = df["Operational_Cost_USD"] / (df["Distance_Traveled_nm"] + 1e-5)
    print("✔ Feature engineered: Cost_per_nm")
    
# ---------------------------------------
# NaN Safety Check (after OHE + Ordinal)
# ---------------------------------------

# Check which columns still have NaN
nan_cols = df.columns[df.isnull().any()].tolist()
if nan_cols:
    print(f"\n⚠ NaN found in columns after encoding: {nan_cols}")
    # Print unique values to see what caused it
    for col in nan_cols:
        print(f"  {col} unique values in raw: {df[col].unique()}")
    # Fix: fill remaining NaN with median for numeric cols
    df = df.fillna(df.median(numeric_only=True))
    print("✔ Remaining NaN filled with median.")
else:
    print("\n✔ No NaN values — safe to proceed.")

# ---------------------------------------
# Step 8: Scale Features
# ---------------------------------------

scaler = StandardScaler()
scaled_array = scaler.fit_transform(df)
df_scaled = pd.DataFrame(scaled_array, columns=df.columns)

print(f"\n✔ All {len(df.columns)} features standardized.")

# ---------------------------------------
# Step 9: PCA Info
# ---------------------------------------

pca = PCA(n_components=0.95)
pca_result = pca.fit_transform(df_scaled)

print(f"\n✔ PCA Info (95% variance):")
print(f"   Original Features : {df_scaled.shape[1]}")
print(f"   PCA Components    : {pca_result.shape[1]}")
print(f"   Variance Explained: {sum(pca.explained_variance_ratio_)*100:.2f}%")

# ---------------------------------------
# Step 10: Correlation Heatmap
# ---------------------------------------

plt.figure(figsize=(16, 12))
sns.heatmap(df_scaled.corr(), annot=False, cmap="coolwarm", linewidths=0.3)
plt.title("Feature Correlation Heatmap (Scaled)")
plt.tight_layout()
plt.savefig(PROCESSED_DIR / "correlation_heatmap.png", dpi=150)
plt.close()
print("\n✔ Correlation heatmap saved.")

# ---------------------------------------
# Step 11: Save
# ---------------------------------------

OUTPUT_PATH = PROCESSED_DIR / "Ship_Performance_Processed_Dataset.csv"
df_scaled.to_csv(OUTPUT_PATH, index=False)

print(f"\n✔ Saved to: {OUTPUT_PATH}")
print(f"   Final Shape: {df_scaled.shape}")
print(df_scaled.head())


