from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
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
# Step 1: Handle Date Column
# ---------------------------------------

if "Date" in df.columns:
    df["Date"] = pd.to_datetime(df["Date"])
    df["Month"]       = df["Date"].dt.month
    df["DayOfWeek"]   = df["Date"].dt.dayofweek
    df["Quarter"]     = df["Date"].dt.quarter
    df["WeekOfYear"]  = df["Date"].dt.isocalendar().week.astype(int)
    df = df.drop(columns=["Date"])
    print("✔ Date column extracted and dropped.")

# ---------------------------------------
# Step 2: Encode Categorical Columns
# ---------------------------------------

cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
print(f"\nCategorical Columns Found: {cat_cols}")

le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col].astype(str))
    print(f"  ✔ Encoded: {col}")

# ---------------------------------------
# Step 3: Check & Handle Missing Values
# ---------------------------------------

missing = df.isnull().sum()
missing = missing[missing > 0]

if not missing.empty:
    print(f"\nMissing Values Found:\n{missing}")
    # Fill numeric columns with median
    for col in missing.index:
        df[col].fillna(df[col].median(), inplace=True)
    print("✔ Missing values filled with median.")
else:
    print("\n✔ No missing values found.")

# ---------------------------------------
# Step 4: Remove Duplicates
# ---------------------------------------

before = len(df)
df = df.drop_duplicates()
after = len(df)
print(f"\n✔ Duplicates removed: {before - after} rows dropped.")

# ---------------------------------------
# Step 5: Outlier Capping (IQR Method)
# ---------------------------------------

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

print(f"\nCapping outliers in {len(num_cols)} numeric columns...")
for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    before_count = ((df[col] < lower) | (df[col] > upper)).sum()
    df[col] = df[col].clip(lower, upper)
    print(f"  ✔ {col}: {before_count} outliers capped.")

# ---------------------------------------
# Step 6: Feature Engineering
# ---------------------------------------

# Speed efficiency ratio
if "Speed_Over_Ground_knots" in df.columns and "Average_Load_Percentage" in df.columns:
    df["Speed_Load_Ratio"] = df["Speed_Over_Ground_knots"] / (df["Average_Load_Percentage"] + 1e-5)
    print("\n✔ Feature engineered: Speed_Load_Ratio")

# Voyage intensity
if "Weekly_Voyage_Count" in df.columns and "Average_Load_Percentage" in df.columns:
    df["Voyage_Intensity"] = df["Weekly_Voyage_Count"] * df["Average_Load_Percentage"]
    print("✔ Feature engineered: Voyage_Intensity")

# ---------------------------------------
# Step 7: Normalize / Scale Features
# ---------------------------------------

scaler = StandardScaler()
scaled_array = scaler.fit_transform(df)
df_scaled = pd.DataFrame(scaled_array, columns=df.columns)

print(f"\n✔ All {len(df.columns)} features standardized (mean=0, std=1).")

# ---------------------------------------
# Step 8: Optional PCA Check (for info only)
# ---------------------------------------

pca = PCA(n_components=0.95)  # keep 95% variance
pca_result = pca.fit_transform(df_scaled)

print(f"\n✔ PCA Info (95% variance retained):")
print(f"   Original Features : {df_scaled.shape[1]}")
print(f"   PCA Components    : {pca_result.shape[1]}")
print(f"   Variance Explained: {sum(pca.explained_variance_ratio_)*100:.2f}%")

# ---------------------------------------
# Step 9: Correlation Heatmap (saved)
# ---------------------------------------

plt.figure(figsize=(14, 10))
sns.heatmap(df_scaled.corr(), annot=False, cmap="coolwarm", linewidths=0.3)
plt.title("Feature Correlation Heatmap (Scaled)")
plt.tight_layout()
plt.savefig(PROCESSED_DIR / "correlation_heatmap.png", dpi=150)
plt.close()
print("\n✔ Correlation heatmap saved.")

# ---------------------------------------
# Step 10: Save Processed Dataset
# ---------------------------------------

OUTPUT_PATH = PROCESSED_DIR / "Ship_Performance_Dataset.csv"
df_scaled.to_csv(OUTPUT_PATH, index=False)

print(f"\n✔ Processed dataset saved to: {OUTPUT_PATH}")
print(f"   Final Shape: {df_scaled.shape}")
print(f"\nProcessed Data Preview:")
print(df_scaled.head())