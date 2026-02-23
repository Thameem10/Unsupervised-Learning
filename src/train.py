import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.decomposition import PCA

from utils import load_data

# ---------------------------------------
# Load Data — 5 Performance Features Only
# ---------------------------------------

df = load_data("Ship_Performance_Processed_Dataset.csv")

performance_cols = [
    "Efficiency_nm_per_kWh",
    "Profit_per_Voyage",
    "Operational_Cost_USD",
    "Average_Load_Percentage",
    "Turnaround_Time_hours"
]

BASE_DIR = Path(__file__).resolve().parent.parent
PLOT_DIR  = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
PLOT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

X = df[performance_cols].values
print(f"Using features : {performance_cols}")
print(f"Dataset Shape  : {X.shape}")

# ---------------------------------------
# Step 1: Build Composite Performance Score
# Each feature contributes based on whether
# higher or lower = better performance
# ---------------------------------------

df_seg = df[performance_cols].copy()

# Score Formula:
#  + Efficiency_nm_per_kWh   → higher = better (more miles per fuel)
#  + Profit_per_Voyage        → higher = better (more profit)
#  - Operational_Cost_USD     → lower  = better (less cost)
#  + Average_Load_Percentage  → higher = better (fuller ship = less waste)
#  - Turnaround_Time_hours    → lower  = better (faster port operations)

df_seg["Performance_Score"] = (
      df_seg["Efficiency_nm_per_kWh"]
    + df_seg["Profit_per_Voyage"]
    - df_seg["Operational_Cost_USD"]
    + df_seg["Average_Load_Percentage"]
    - df_seg["Turnaround_Time_hours"]
)

print(f"\nPerformance Score Stats:")
print(f"  Min   : {df_seg['Performance_Score'].min():.3f}")
print(f"  Max   : {df_seg['Performance_Score'].max():.3f}")
print(f"  Mean  : {df_seg['Performance_Score'].mean():.3f}")
print(f"  Median: {df_seg['Performance_Score'].median():.3f}")

# ---------------------------------------
# Step 2: Assign Tiers Based on Percentiles
# Bottom 33% → Low Performance
# Middle 33% → Average Performance
# Top    33% → High Performance
# ---------------------------------------

low_threshold  = df_seg["Performance_Score"].quantile(0.33)
high_threshold = df_seg["Performance_Score"].quantile(0.67)

print(f"\nTier Thresholds:")
print(f"  Low  Performance : Score < {low_threshold:.3f}  (bottom 33%)")
print(f"  Avg  Performance : {low_threshold:.3f} ≤ Score < {high_threshold:.3f}  (middle 33%)")
print(f"  High Performance : Score ≥ {high_threshold:.3f}  (top 33%)")

def assign_tier(score):
    if score >= high_threshold:
        return 2    # High Performance
    elif score >= low_threshold:
        return 1    # Average Performance
    else:
        return 0    # Low Performance

df_seg["Cluster"] = df_seg["Performance_Score"].apply(assign_tier)
labels = df_seg["Cluster"].values

# ---------------------------------------
# Step 3: Evaluation Metrics
# ---------------------------------------

print("\n" + "="*50)
print("        EVALUATION METRICS")
print("="*50)

sil = silhouette_score(X, labels, sample_size=1000, random_state=42)
db  = davies_bouldin_score(X, labels)
ch  = calinski_harabasz_score(X, labels)

print(f"Silhouette Score       : {sil:.4f}   (Higher is better | -1 to 1)")
print(f"Davies-Bouldin Score   : {db:.4f}   (Lower is better  | 0 = perfect)")
print(f"Calinski-Harabasz Score: {ch:.4f}   (Higher is better)")

# ---------------------------------------
# Step 4: Health Diagnosis
# ---------------------------------------

print("\n" + "="*50)
print("        MODEL HEALTH DIAGNOSIS")
print("="*50)

if sil >= 0.5:
    print("✔  Silhouette ≥ 0.5 → Strong, well-separated clusters.")
elif sil >= 0.25:
    print("⚠  Silhouette 0.25–0.5 → Moderate clusters.")
else:
    print("✘  Silhouette < 0.25 → Weak clusters.")

if db <= 1.0:
    print("✔  Davies-Bouldin ≤ 1.0 → Well-separated clusters.")
elif db <= 2.0:
    print("⚠  Davies-Bouldin 1.0–2.0 → Moderate separation.")
else:
    print("✘  Davies-Bouldin > 2.0 → Poor separation.")

if ch >= 1000:
    print("✔  Calinski-Harabasz ≥ 1000 → Dense, well-defined clusters.")
elif ch >= 200:
    print("⚠  Calinski-Harabasz 200–1000 → Acceptable.")
else:
    print("✘  Calinski-Harabasz < 200 → Poorly defined clusters.")

# ---------------------------------------
# Step 5: Cluster Summary
# ---------------------------------------

print("\n" + "="*50)
print("        CLUSTER SUMMARY")
print("="*50)

cluster_names = {0: "Low Performance", 1: "Average Performance", 2: "High Performance"}

print(f"\nCluster Sizes:")
for cluster_id, count in df_seg["Cluster"].value_counts().sort_index().items():
    pct = count / len(df_seg) * 100
    print(f"  Cluster {cluster_id} ({cluster_names[cluster_id]}): {count} ships ({pct:.1f}%)")

print(f"\nCluster Means (performance features):")
summary = df_seg.groupby("Cluster")[performance_cols].mean().round(3)
summary.index = [f"{i} - {cluster_names[i]}" for i in summary.index]
print(summary)

print(f"\nWhat each cluster means:")
print(f"  Cluster 0 — Low Performance  : High cost, low efficiency, slow turnaround")
print(f"  Cluster 1 — Average Perf.    : Moderate across all metrics")
print(f"  Cluster 2 — High Performance : Low cost, high efficiency, high profit")

# ---------------------------------------
# Step 6: Performance Score Distribution
# ---------------------------------------

plt.figure(figsize=(10, 5))
colors_map = {0: "tomato", 1: "gold", 2: "mediumseagreen"}
tier_labels = {0: "Low (0)", 1: "Average (1)", 2: "High (2)"}

for tier in [0, 1, 2]:
    subset = df_seg[df_seg["Cluster"] == tier]["Performance_Score"]
    plt.hist(subset, bins=40, alpha=0.65,
             color=colors_map[tier], label=tier_labels[tier], edgecolor="white")

plt.axvline(low_threshold,  color="orange", linestyle="--", linewidth=1.5,
            label=f"Low→Avg threshold ({low_threshold:.2f})")
plt.axvline(high_threshold, color="green",  linestyle="--", linewidth=1.5,
            label=f"Avg→High threshold ({high_threshold:.2f})")
plt.title("Performance Score Distribution by Tier")
plt.xlabel("Composite Performance Score")
plt.ylabel("Number of Ships")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(PLOT_DIR / "performance_score_distribution.png", dpi=150)
plt.close()
print("\n✔ Performance score distribution plot saved.")

# ---------------------------------------
# Step 7: Cluster Visualization (2D PCA)
# PCA only for plotting — not for training
# ---------------------------------------

pca_plot = PCA(n_components=2, random_state=42)
X_plot   = pca_plot.fit_transform(X)

plt.figure(figsize=(10, 7))
for tier in [0, 1, 2]:
    mask = labels == tier
    plt.scatter(X_plot[mask, 0], X_plot[mask, 1],
                c=colors_map[tier],
                label=f"Cluster {tier}: {cluster_names[tier]} ({mask.sum()})",
                alpha=0.6, s=15)

plt.title("Ship Performance Clusters (2D View) | Rule-Based Segmentation")
plt.xlabel("Component 1")
plt.ylabel("Component 2")
plt.legend(loc="best", fontsize=9)
plt.tight_layout()
plt.savefig(PLOT_DIR / "cluster_pca.png", dpi=150)
plt.close()
print("✔ Cluster visualization saved.")

# ---------------------------------------
# Step 8: Feature Boxplots per Cluster
# Shows what makes each cluster different
# ---------------------------------------

fig, axes = plt.subplots(1, 5, figsize=(18, 5))
fig.suptitle("Feature Distribution per Performance Tier", fontsize=13)

for i, col in enumerate(performance_cols):
    data_by_tier = [
        df_seg[df_seg["Cluster"] == tier][col].values
        for tier in [0, 1, 2]
    ]
    bp = axes[i].boxplot(data_by_tier,
                         patch_artist=True,
                         tick_labels=["Low", "Avg", "High"])
    for patch, color in zip(bp["boxes"], ["tomato", "gold", "mediumseagreen"]):
        patch.set_facecolor(color)
    axes[i].set_title(col.replace("_", "\n"), fontsize=8)
    axes[i].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(PLOT_DIR / "feature_boxplots.png", dpi=150)
plt.close()
print("✔ Feature boxplots saved.")

# ---------------------------------------
# Step 9: Save Model + Labeled Data
# ---------------------------------------

# Save the thresholds as the "model"
# (so predict.py can use same logic)
model_info = {
    "type"             : "rule_based_segmentation",
    "performance_cols" : performance_cols,
    "low_threshold"    : low_threshold,
    "high_threshold"   : high_threshold,
    "cluster_names"    : cluster_names
}

joblib.dump(model_info, MODEL_DIR / "ship_clustering_model.pkl")
print("✔ Model (thresholds) saved.")

df_result = df.copy()
df_result["Cluster"]           = labels
df_result["Performance_Tier"]  = df_seg["Cluster"].map(cluster_names)
df_result["Performance_Score"] = df_seg["Performance_Score"].values
df_result.to_csv(PLOT_DIR / "Ship_Performance_Clustered.csv", index=False)
print("✔ Clustered data saved.")

print("\nDone!")